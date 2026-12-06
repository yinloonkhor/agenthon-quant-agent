"""Tests for 6_11a: the repeated-error breaker (same error in 2 of the last 3 script runs) and the save-early note.

Run in the agent image, like tests/test_smol.py (the full-loop tests use its fake House server)."""
from __future__ import annotations

import pathlib
import sys
import unittest

HERE = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "tests"))
from test_smol import FINISH, HAVE_OPENAI, HAVE_STACK, TestFullLoop, last, tmp  # noqa: E402

STABLE_RESIDUAL = """solve.py failed (exit code 1):
Processed 695 months
Traceback (most recent call last):
  File "{work}/solve.py", line {line}, in <module>
    X = np.column_stack([np.ones(len(ids_form)), beta_series.loc[ids_form].values])
                                                 ~~~~~~~~~~~~~~~^^^^^^^^^^
  [... 1 library frame ...]
  File "/usr/local/lib/python3.13/site-packages/pandas/core/indexing.py", line 2787, in check_dict_or_set_indexers
    raise TypeError(
TypeError: Passing a set as an indexer is not supported. Use a list instead."""

SYNTAX = """solve.py failed (exit code 1):
Traceback (most recent call last):
  File "/agent/t1_runner.py", line 159, in main
    code = compile(text, str(script), "exec")
  File "{work}/solve.py", line {line}
    bs_g = bs_all[opt_key]['greeks]
                           ^
SyntaxError: unterminated string literal (detected at line {line})"""


class TestParsing(unittest.TestCase):
    def setUp(self) -> None:
        import solve

        self.solve = solve
        self.work = tmp()

    def test_the_signature_masks_numbers_and_keeps_the_scripts_line(self) -> None:
        a = self.solve.run_failure(STABLE_RESIDUAL.format(work=self.work.as_posix(), line=234), (self.work,))
        b = self.solve.run_failure(STABLE_RESIDUAL.format(work=self.work.as_posix(), line=277), (self.work,))
        self.assertEqual(a["key"], "TypeError: Passing a set as an indexer is not supported. Use a list instead.")
        self.assertEqual((a["kind"], a["line"], b["line"]), ("TypeError", 234, 277))
        self.assertEqual(a["key"], b["key"])
        s1 = self.solve.run_failure(SYNTAX.format(work=self.work.as_posix(), line=552), (self.work,))
        s2 = self.solve.run_failure(SYNTAX.format(work=self.work.as_posix(), line=638), (self.work,))
        self.assertEqual((s1["kind"], s1["line"]), ("SyntaxError", 552))  # a frame without ", in ..."
        self.assertEqual(s1["key"], s2["key"])
        self.assertEqual(self.solve.mask_message("invalid literal for int() with base 10: ''"),
                         "invalid literal for int() with base #: ''")
        self.assertNotEqual(self.solve.mask_message("KeyError: 'CIK'"), self.solve.mask_message("KeyError: '#M'"))
        self.assertIsNone(self.solve.run_failure("no traceback here", (self.work,)))

    def test_the_note_is_short_and_quotes_the_line(self) -> None:
        script = self.work / "solve.py"
        script.write_text("\n".join(f"x{k} = {k}" + " # pad" * 40 for k in range(1, 30)), encoding="utf-8")
        found = self.solve.run_failure(STABLE_RESIDUAL.format(work=self.work.as_posix(), line=10), (self.work,))
        note = self.solve.same_error_note(found, 2, 2, 8, script)
        self.assertLessEqual(len(note), self.solve.SAME_ERROR_MAX_CHARS)
        self.assertIn("(before: line 8)", note)
        self.assertIn(">   10  x10 = 10", note)
        self.assertIn("Change approach", note)


@unittest.skipUnless(HAVE_OPENAI and HAVE_STACK, "openai and pandas are installed in the agent image")
class TestBreakerLoop(unittest.TestCase):
    setUp, tearDown = TestFullLoop.setUp, TestFullLoop.tearDown  # the fake-House harness, without its tests
    run_agent, write_solve = TestFullLoop.run_agent, TestFullLoop.write_solve

    def test_a_repeated_error_gets_the_note_once_with_its_lines(self) -> None:
        code = "import sys\nv = ''\nn = int(v)\nprint(n)\n"
        replies = [
            [("write_file", {"path": "s.py", "content": code})],
            [("edit_file", {"path": "s.py", "old_text": "import sys", "new_text": "import sys  # same line"})],
            [("edit_file", {"path": "s.py", "old_text": "n = int(v)", "new_text": "n = {}[v]"})],  # KeyError
            [("edit_file", {"path": "s.py", "old_text": "import sys  # same line", "new_text": "import sys\nimport os"})],
            FINISH,
        ]
        house = self.run_agent(lambda n: replies[min(n, len(replies)) - 1])
        results = [last(body)["content"] for body in house.bodies[1:5]]
        self.assertNotIn("[Same error again", results[0])  # the first ValueError
        self.assertIn("[Same error again: 2 of your last 2 runs failed with ValueError: invalid literal for int()",
                      results[1])
        self.assertIn("It fails at line 3 of s.py again", results[1])
        self.assertIn(">    3  n = int(v)", results[1])
        self.assertIn("     2  v = ''", results[1])
        self.assertNotIn("same error as before at line", results[1])  # tools' shorter mark is replaced
        self.assertEqual(results[1].count("[Same error again"), 1)
        self.assertNotIn("[Same error again", results[2])  # a different error (KeyError)
        # the code moved down a line (now `n = {}[v]` sits at 4, so this is the KeyError again: 2 of the last 3)
        self.assertIn("[Same error again: 2 of your last 3 runs failed with KeyError", results[3])
        self.assertIn("It now fails at line 4 of s.py (before: line 3)", results[3])
        self.assertEqual(house.log.count("note: same error again"), 2)

    def test_a_syntax_error_shows_its_lines_the_first_time(self) -> None:
        code = "a = 1\nb = 2\nc = 'open\nd = 4\n"
        house = self.run_agent(lambda n: [("write_file", {"path": "s.py", "content": code})] if n == 1 else FINISH)
        result = last(house.bodies[1])["content"]
        self.assertIn("[Lines around line 3 of s.py:]", result)
        self.assertIn(">    3  c = 'open", result)
        self.assertIn("     1  a = 1", result)
        self.assertIn("note: lines around the syntax error at line 3 shown", house.log)

    def test_a_syntax_error_from_run_file_shows_its_lines(self) -> None:
        (self.work / "t.py").write_text("a = 1\nb = (2,\nc = 3\n", encoding="utf-8")
        house = self.run_agent(lambda n: [("run_file", {"path": "t.py"})] if n == 1 else FINISH)
        result = last(house.bodies[1])["content"]
        self.assertIn("[Lines around line 2 of t.py:]", result)
        self.assertIn(">    2  b = (2,", result)

    def test_the_save_early_note_fires_once_at_half_the_requests(self) -> None:
        (self.task / "instruction.md").write_text(
            "Double each price. Save `/app/output/results.csv` and `/app/output/summary.json`.", encoding="utf-8")
        house = self.run_agent(lambda n: [("python", {"code": "x = 1"})])
        texts = [last(body)["content"] for body in house.bodies]
        hits = [k for k, text in enumerate(texts) if "files named in the task are not saved yet: results.csv, " in text
                and "[Budget] Half of your requests are used, and 2 of 2" in text]
        self.assertEqual(hits, [self.solve.MAX_REQUESTS - self.solve.SAVE_EARLY_LEFT])
        self.assertIn("Write every remaining file now", texts[hits[0]])
        self.assertFalse(any("Every file named in the task should be saved by now" in t for t in texts))
        self.assertEqual(house.log.count("note: save-early"), 1)

    def test_the_save_early_note_fires_once_at_half_the_time(self) -> None:
        (self.task / "instruction.md").write_text("Save `/app/output/results.csv`.", encoding="utf-8")
        share, self.solve.SAVE_EARLY_TIME_SHARE = self.solve.SAVE_EARLY_TIME_SHARE, 0.0  # half the time is now
        try:
            house = self.run_agent(lambda n: [("python", {"code": "x = 1"})] if n < 15 else FINISH)
        finally:
            self.solve.SAVE_EARLY_TIME_SHARE = share
        texts = [last(body)["content"] for body in house.bodies]
        hits = [k for k, text in enumerate(texts) if "Half of your time is used" in text]
        self.assertEqual(hits, [1])
        self.assertIn("1 of 1 files named in the task are not saved yet: results.csv", texts[1])
        self.assertFalse(any("Half of your requests are used" in t for t in texts))  # replaced, not repeated
        self.assertEqual(house.log.count("note: save-early"), 1)

    def test_no_save_early_note_when_the_files_are_saved(self) -> None:
        share, self.solve.SAVE_EARLY_TIME_SHARE = self.solve.SAVE_EARLY_TIME_SHARE, 0.0
        try:
            house = self.run_agent(lambda n: self.write_solve() if n == 1 else [("python", {"code": "x = 1"})]
                                   if n < 4 else FINISH)
        finally:
            self.solve.SAVE_EARLY_TIME_SHARE = share
        self.assertNotIn("note: save-early", house.log)


del TestFullLoop  # its tests run in test_smol.py

if __name__ == "__main__":
    unittest.main()
