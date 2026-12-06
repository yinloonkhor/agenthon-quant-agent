"""Tests for 7_21c: the failing region of a first-time runtime error is shown with the failed run (so the fix needs no
read_file first), and an edit whose first line and later lines sit at different offsets from the file is re-indented
line group by line group instead of being refused.

Run in the agent image, like tests/test_smol.py (the full-loop tests use its fake House server)."""
from __future__ import annotations

import pathlib
import sys
import unittest

HERE = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "tests"))
import tools  # noqa: E402
import test_smol  # noqa: E402
from test_smol import FINISH, HAVE_OPENAI, HAVE_STACK, last, tmp  # noqa: E402  (not TestFullLoop: pytest would collect it again)

# a 24-line script whose line 16 raises a KeyError on its first run
FAILING = "\n".join([f"a{k} = {k}" for k in range(1, 15)] + ["d = {'x': 1}", "v = d['y']", "print(v)"]
                    + [f"b{k} = {k}" for k in range(1, 8)]) + "\n"


class TestFailLines(unittest.TestCase):
    def setUp(self) -> None:
        import solve

        self.solve = solve
        self.work = tmp()

    def test_the_window_is_twelve_before_and_five_after(self) -> None:
        script = self.work / "s.py"
        script.write_text(FAILING, encoding="utf-8")
        note, first, last_ = self.solve.fail_lines_note(script, 16)
        self.assertEqual((first, last_), (4, 21))
        self.assertIn("[Lines 4-21 of s.py as it is now, around line 16 where it failed (marked >)", note)
        self.assertIn(">   16  v = d['y']", note)
        self.assertIn("     4  a4 = 4", note)
        self.assertNotIn("     3  a3 = 3", note)
        self.assertIn("    21  b4 = 4", note)
        self.assertNotIn("b5 = 5", note)

    def test_the_window_narrows_to_fit_and_stays_inside_the_file(self) -> None:
        script = self.work / "s.py"
        script.write_text("\n".join(f"x{k} = '{'p' * 150}'" for k in range(1, 40)) + "\n", encoding="utf-8")
        note, first, last_ = self.solve.fail_lines_note(script, 20)
        self.assertLessEqual(len(note), self.solve.FAIL_MAX_CHARS + 300)
        self.assertEqual((first, last_), (12, 23))  # (8, 3): 12 lines of about 165 characters fit, 18 do not
        short = self.work / "t.py"
        short.write_text("a = 1\nb = c\n", encoding="utf-8")
        self.assertEqual(self.solve.fail_lines_note(short, 2)[1:], (1, 2))
        self.assertIsNone(self.solve.fail_lines_note(short, 9))
        self.assertIsNone(self.solve.fail_lines_note(self.work / "missing.py", 1))


@unittest.skipUnless(HAVE_OPENAI and HAVE_STACK, "openai and pandas are installed in the agent image")
class TestFailLinesLoop(unittest.TestCase):
    setUp, tearDown = test_smol.TestFullLoop.setUp, test_smol.TestFullLoop.tearDown
    run_agent = test_smol.TestFullLoop.run_agent

    def test_a_first_runtime_error_shows_its_region_and_a_repeat_gets_the_breaker(self) -> None:
        replies = [
            [("write_file", {"path": "s.py", "content": FAILING})],
            [("edit_file", {"path": "s.py", "old_text": "a1 = 1", "new_text": "a1 = 10"})],  # the same KeyError
            FINISH,
        ]
        house = self.run_agent(lambda n: replies[min(n, len(replies)) - 1])
        first, second = (last(body)["content"] for body in house.bodies[1:3])
        self.assertIn("KeyError", first)
        self.assertIn("[Lines 4-21 of s.py as it is now, around line 16 where it failed (marked >)", first)
        self.assertIn(">   16  v = d['y']", first)
        self.assertIn("note: lines 4-21 around the failing line 16 of s.py shown", house.log)
        self.assertIn("[Same error again", second)  # the breaker's own note, not this one
        self.assertNotIn("as it is now, around line", second)
        self.assertEqual(house.log.count("around the failing line"), 1)

    def test_a_syntax_error_keeps_its_own_note(self) -> None:
        house = self.run_agent(lambda n: [("write_file", {"path": "s.py", "content": "a = 1\nb = (2,\nc = 3\n"})]
                               if n == 1 else FINISH)
        result = last(house.bodies[1])["content"]
        self.assertIn("[Lines around line", result)
        self.assertNotIn("as it is now, around line", result)
        self.assertNotIn("around the failing line", house.log)


class TestSplitReindent(unittest.TestCase):
    def setUp(self) -> None:
        self.work = tmp()
        self.fns = tools.make_tools(self.work, self.work, 10)

    def test_reindent_split_shifts_the_first_line_and_the_rest_by_their_own_offsets(self) -> None:
        old = "# Map CIK\n  a = 1\n  b = 2"
        new = "# Map CIK to order\n  a = 1\n\n  b = 3"
        self.assertEqual(tools.reindent_split(new, old, ["# Map CIK", "a = 1", "b = 2"]),
                         "# Map CIK to order\na = 1\n\nb = 3")
        old2 = "x = f(1)\n    y = x"  # the first line sent without its indent
        self.assertEqual(tools.reindent_split("x = f(2)\n    y = x + 1", old2, ["    x = f(1)", "    y = x"]),
                         "    x = f(2)\n    y = x + 1")
        self.assertIsNone(tools.reindent_split("a\nb", "a\n  b", ["  a", "    b"]))  # one offset: reindent's job
        self.assertIsNone(tools.reindent_split("a\nb\nc", "a\n  b\n    c", ["a", "b", "c"]))  # later offsets differ
        self.assertIsNone(tools.reindent_split("a", "a", ["  a"]))

    def test_an_edit_with_extra_indent_after_its_first_line_is_applied(self) -> None:
        script = self.work / "s.py"
        script.write_text("import os\n\n# Map CIK\na = 1\nb = 2\nprint(a + b)\n", encoding="utf-8")
        result = self.fns["edit_file"]("s.py", "# Map CIK\n  a = 1\n  b = 2", "# Map CIK\n  a = 10\n  b = 20")
        self.assertIn(tools.SPLIT_SHIFT_MARK, result)
        self.assertEqual(script.read_text(encoding="utf-8"), "import os\n\n# Map CIK\na = 10\nb = 20\nprint(a + b)\n")

    def test_an_edit_whose_first_line_lost_its_indent_is_applied(self) -> None:
        script = self.work / "s.py"
        script.write_text("def f(x):\n    y = x * 2\n    return y\n", encoding="utf-8")
        result = self.fns["edit_file"]("s.py", "y = x * 2\n    return y", "y = x * 3\n    return y + 1")
        self.assertIn("edited s.py", result)
        self.assertEqual(script.read_text(encoding="utf-8"), "def f(x):\n    y = x * 3\n    return y + 1\n")

    def test_an_edit_that_parses_with_one_shift_is_unchanged(self) -> None:
        script = self.work / "s.py"
        script.write_text("def f(x):\n    if x:\n        return 1\n    return 0\n", encoding="utf-8")
        result = self.fns["edit_file"]("s.py", "if x:\n    return 1", "if x > 0:\n    return 2")
        self.assertNotIn(tools.SPLIT_SHIFT_MARK, result)
        self.assertEqual(script.read_text(encoding="utf-8"),
                         "def f(x):\n    if x > 0:\n        return 2\n    return 0\n")

    def test_an_edit_still_broken_after_both_shifts_is_refused(self) -> None:
        script = self.work / "s.py"
        before = "# Map CIK\na = 1\nb = 2\n"
        script.write_text(before, encoding="utf-8")
        with self.assertRaises(SyntaxError):
            self.fns["edit_file"]("s.py", "# Map CIK\n  a = 1\n  b = 2", "# Map CIK\n  a = (1\n  b = 2")
        self.assertEqual(script.read_text(encoding="utf-8"), before)


if __name__ == "__main__":
    unittest.main()
