"""Tests for 7_11a: text mode runs the script so far (and ends after TEXT_CHAIN_MAX cut parts or a failed part), and
read_file widens a part of a script to whole top-level statements (and counts a negative offset from the end)."""
from __future__ import annotations

import contextlib
import io
import os
import pathlib
import sys
import unittest

HERE = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "tests"))
import tools  # noqa: E402
from test_smol import FINISH, HAVE_OPENAI, HAVE_STACK, FakeHouse, last, tmp  # noqa: E402

SCRIPT = (["import math", "", "x = 1", "for i in range(3):"] + [f"    x += {i}  # body {i}" for i in range(12)]
          + ["", "def f(a):", "    b = a + 1", "    return b", "", "print(x)"])


class TestWidenWindow(unittest.TestCase):
    def test_a_window_inside_a_loop_is_widened_to_the_whole_loop(self) -> None:
        # lines 8-10 (0-based 7..10) are inside the for loop that starts at index 3 and ends before the blank at 16
        self.assertEqual(tools.widen_window(SCRIPT, 7, 10), (3, 16))

    def test_a_window_on_whole_statements_is_unchanged(self) -> None:
        self.assertEqual(tools.widen_window(SCRIPT, 17, 20), (17, 20))
        self.assertEqual(tools.widen_window(SCRIPT, 0, 3), (0, 3))

    def test_a_long_or_wide_window_is_not_widened(self) -> None:
        lines = ["for i in range(3):"] + ["    y = 'x' * 10  # " + "z" * 300 for _ in range(60)] + ["print(1)"]
        self.assertEqual(tools.widen_window(lines, 30, 32), (30, 32))  # widened text would pass WIDEN_CHARS
        self.assertEqual(tools.widen_window(SCRIPT, 1, 1 + tools.WIDEN_MAX_ASKED + 1), (1, 122))

    def test_no_boundary_near_pads_a_few_lines(self) -> None:
        lines = ["def main():"] + [f"    v{i} = {i}" for i in range(200)]
        self.assertEqual(tools.widen_window(lines, 100, 110), (100 - tools.WIDEN_PAD, 110 + tools.WIDEN_PAD))


class TestReadFile(unittest.TestCase):
    def setUp(self) -> None:
        self.work, self.task = tmp(), tmp()
        self.fns = tools.make_tools(self.task, self.work, 10)
        (self.work / "solve.py").write_text("\n".join(SCRIPT) + "\n", encoding="utf-8")

    def test_a_part_of_a_script_is_widened_and_says_so(self) -> None:
        text = self.fns["read_file"]("solve.py", offset=7, limit=3)
        self.assertIn("    4  for i in range(3):", text)
        self.assertIn("   16      x += 11  # body 11", text)
        self.assertIn("[lines 8-10 asked for; widened to 4-16 to show whole top-level statements]", text)

    def test_a_negative_offset_counts_from_the_end(self) -> None:
        text = self.fns["read_file"]("solve.py", offset=-2, limit=2)
        self.assertIn("   21  \n   22  print(x)\n", text)  # (widened back to the statement before, too)
        self.assertNotIn("    1  import math", text)
        self.assertIn("[offset -2 counts from the end: the last 2 lines]", text)

    def test_a_data_file_is_not_widened(self) -> None:
        (self.work / "data.txt").write_text("\n".join(SCRIPT) + "\n", encoding="utf-8")
        text = self.fns["read_file"]("data.txt", offset=7, limit=3)
        self.assertNotIn("widened", text)
        self.assertEqual(text.count("\n"), 3)


@unittest.skipUnless(HAVE_OPENAI and HAVE_STACK, "openai and pandas are installed in the agent image")
class TestTextModeRunsSoFar(unittest.TestCase):
    def setUp(self) -> None:
        import solve

        self.solve = solve
        self.task, self.out, self.work = tmp(), tmp(), tmp()
        (self.task / "instruction.md").write_text("Double each price.\n\n## Output\n- `results.csv`\n- `summary.json`\n",
                                                  encoding="utf-8")
        (self.task / "prices.csv").write_text("id,price\na,1.5\nb,2.0\n", encoding="utf-8")
        self.saved_cwd = os.getcwd()
        os.environ.update(MODEL_TOKEN="t", MODEL_NAME="m", AGENT_WORKDIR=str(self.work), AGENT_SKILLS="none")

    def tearDown(self) -> None:
        os.chdir(self.saved_cwd)
        for k in ("MODEL_ENDPOINT", "MODEL_TOKEN", "MODEL_NAME", "AGENT_WORKDIR", "AGENT_SKILLS"):
            os.environ.pop(k, None)

    def run_agent(self, replies) -> FakeHouse:
        house = FakeHouse(replies)
        os.environ["MODEL_ENDPOINT"] = house.url
        err = io.StringIO()
        try:
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err):
                self.assertEqual(self.solve.main(["solve", "--task-dir", str(self.task), "--out", str(self.out)]), 0)
        finally:
            house.close()
        house.log = err.getvalue()
        return house

    LOST = {"calls": [], "content": "", "finish": "length"}

    def test_a_cut_part_that_parses_is_run_and_saves_its_file(self) -> None:
        part = ("```python\nimport pandas as pd\ndf = pd.read_csv(r'" + str(self.task / "prices.csv") + "')\n"
                "df['price'] = df['price'] * 2\ndf.to_csv(r'" + str(self.out / "results.csv") + "', index=False)\n"
                "print('saved', len(df))\nimport json\n")
        rest = "```python\njson.dump({'n': len(df)}, open(r'" + str(self.out / "summary.json") + "', 'w'))\n```"
        house = self.run_agent(lambda n: [[("write_file", {"path": "solve.py", "content": "x = 1\n"})], self.LOST,
                                          {"content": part, "finish": "length"},
                                          {"content": rest, "finish": "stop"}, FINISH][min(n, 5) - 1])
        self.assertTrue((self.out / "results.csv").is_file())  # saved while the script was still being sent
        note = last(house.bodies[3])["content"]
        self.assertIn("--- run of solve.py so far", note)
        self.assertIn("saved 2", note)
        self.assertIn("it parses so far; the part so far ran without an error", note)
        self.assertEqual(house.bodies[3].get("tool_choice"), "none")  # still text mode
        self.assertIn("text mode: the script so far parses (7 lines) and was run: ok", house.log)
        self.assertIn("(only the new lines", last(house.bodies[4])["content"])  # the last part ran on its own
        self.assertTrue((self.out / "summary.json").is_file())

    def test_a_cut_part_that_fails_ends_text_mode(self) -> None:
        part = {"content": "```python\ny = undefined_name + 1\nz = 2\n", "finish": "length"}
        house = self.run_agent(lambda n: [[("write_file", {"path": "solve.py", "content": "x = 1\n"})], self.LOST,
                                          part, FINISH][min(n, 4) - 1])
        note = last(house.bodies[3])["content"]
        self.assertIn("NameError", note)
        self.assertIn("The script so far parses, so the harness ran it, and it fails (above)", note)
        self.assertNotIn("tool_choice", house.bodies[3])  # tools again, to fix it
        self.assertIn("was run: failed; text mode ended", house.log)

    def test_a_part_inside_an_open_block_is_not_run(self) -> None:
        part = {"content": "```python\nfor i in range(2):\n    print('loop', i)\n    if i:\n", "finish": "length"}
        house = self.run_agent(lambda n: [[("write_file", {"path": "solve.py", "content": "x = 1\n"})], self.LOST,
                                          part, FINISH][min(n, 4) - 1])
        note = last(house.bodies[3])["content"]
        self.assertIn("not run yet", note)
        self.assertNotIn("--- run of solve.py so far", note)
        self.assertNotIn("was run", house.log)

    def test_a_long_chain_of_cut_parts_ends_text_mode(self) -> None:
        def part(n):  # each part ends inside an open block, so nothing runs
            return {"content": f"```python\nif True:\n    a{n} = {n}\n    if a{n}:\n", "finish": "length"}

        replies = [[("write_file", {"path": "solve.py", "content": "x = 1\n"})], self.LOST]
        replies += [part(k) for k in range(self.solve.TEXT_CHAIN_MAX)] + [FINISH]
        house = self.run_agent(lambda n: replies[min(n, len(replies)) - 1])
        k = 2 + self.solve.TEXT_CHAIN_MAX  # the request after the last cut part
        for i in range(2, k):
            self.assertEqual(house.bodies[i].get("tool_choice"), "none")
        self.assertNotIn("tool_choice", house.bodies[k])
        note = last(house.bodies[k])["content"]
        self.assertIn(f"after {self.solve.TEXT_CHAIN_MAX} plain-text parts in a row", note)
        self.assertIn("first closing the block that is still open", note)
        self.assertIn("results.csv, summary.json", note)
        self.assertIn(f"text mode: {self.solve.TEXT_CHAIN_MAX} cut parts in a row", house.log)

    def test_a_widened_read_is_logged(self) -> None:
        write = [("write_file", {"path": "solve.py", "content": "\n".join(SCRIPT) + "\n", "run": False})]
        read = [("read_file", {"path": "solve.py", "offset": 7, "limit": 3})]
        house = self.run_agent(lambda n: [write, read, FINISH][min(n, 3) - 1])
        self.assertIn("read window widened from lines 8-10 to 4-16", house.log)
        self.assertIn("widened to 4-16", last(house.bodies[2])["content"])


if __name__ == "__main__":
    unittest.main()
