"""4_14: scripts keep their variables between runs; after an append only the new lines run."""
import os
import pathlib
import sys
import tempfile
import time
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import tools  # noqa: E402


class TestKeptState(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = pathlib.Path(self.tmp.name)
        (self.root / "task").mkdir()
        self.fns = tools.make_tools(self.root / "task", self.root, 60)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_a_slow_stage_is_not_rerun_after_an_append(self) -> None:
        self.fns["write_file"]("s.py", "import time\nimport numpy as np\ntime.sleep(2)\nx = np.arange(5)\n"
                                       "def double(v):\n    return 2 * v\nprint('stage 1')\n")
        self.assertIn("stage 1", self.fns["run_file"]("s.py"))
        self.fns["append_file"]("s.py", "print(double(x).sum(), np.pi > 3)\n")
        began = time.monotonic()
        out = self.fns["run_file"]("s.py")
        self.assertLess(time.monotonic() - began, 1.8)  # the sleep did not run again
        self.assertIn("(only the new lines 8-8 ran", out)
        self.assertIn("20 True", out)  # a variable, a function and a module from the earlier lines
        self.assertNotIn("stage 1", out)

    def test_an_edit_of_earlier_lines_runs_the_whole_script(self) -> None:
        self.fns["write_file"]("s.py", "a = 1\nprint('first', a)\n")
        self.fns["run_file"]("s.py")
        self.fns["edit_file"]("s.py", "a = 1", "a = 5")
        out = self.fns["run_file"]("s.py")
        self.assertIn("first 5", out)
        self.assertNotIn("only the new lines", out)

    def test_random_draws_continue_as_in_a_full_run(self) -> None:
        part1 = "import numpy as np\nnp.random.seed(7)\nfirst = np.random.rand()\n"
        part2 = "print(round(np.random.rand(), 12))\n"
        self.fns["write_file"]("s.py", part1)
        self.fns["run_file"]("s.py")
        self.fns["append_file"]("s.py", part2)
        incremental = self.fns["run_file"]("s.py").splitlines()[-1]
        self.fns["write_file"]("full.py", part1 + part2)
        self.assertEqual(incremental, self.fns["run_file"]("full.py").splitlines()[-1])

    def test_fallbacks_to_a_full_run(self) -> None:
        # a name that could not be kept (a generator) makes the new lines fall back to a whole run
        self.fns["write_file"]("s.py", "gen = (i for i in range(3))\nn = 3\nprint('setup')\n")
        self.fns["run_file"]("s.py")
        self.fns["append_file"]("s.py", "print(sum(gen) == 3, n)\n")
        out = self.fns["run_file"]("s.py")
        self.assertIn("setup", out)
        self.assertIn("True 3", out)
        self.assertNotIn("only the new lines", out)
        # new lines that continue an indented block cannot run alone
        self.fns["write_file"]("t.py", "def f():\n    return 1\nprint(f())\n")
        self.fns["run_file"]("t.py")
        self.fns["write_file"]("u.py", "for i in range(2):\n    print('row', i)\n")
        self.fns["run_file"]("u.py")
        self.fns["append_file"]("u.py", "    print('more', i)\n")
        out = self.fns["run_file"]("u.py")
        self.assertIn("more 1", out)
        self.assertIn("row 0", out)

    def test_an_error_in_the_new_lines_keeps_the_earlier_state(self) -> None:
        self.fns["write_file"]("s.py", "import time\ntime.sleep(1.5)\ntotal = 41\n")
        self.fns["run_file"]("s.py")
        self.fns["append_file"]("s.py", "print(total + undefined_name)\n")
        with self.assertRaises(tools.ScriptFailed):
            self.fns["run_file"]("s.py")
        self.fns["edit_file"]("s.py", "undefined_name", "1")
        began = time.monotonic()
        out = self.fns["run_file"]("s.py")
        self.assertIn("42", out)
        self.assertLess(time.monotonic() - began, 1.4)  # still incremental after the fix
        self.assertIsNotNone(tools.kept_state(self.root, self.root / "s.py"))

    def test_traceback_lines_are_the_scripts_own(self) -> None:
        self.fns["write_file"]("s.py", "a = 1\nb = 2\n")
        self.fns["run_file"]("s.py")
        self.fns["append_file"]("s.py", "c = 3\nraise ValueError('boom')\n")
        with self.assertRaises(tools.ScriptFailed) as caught:
            self.fns["run_file"]("s.py")
        self.assertIn("line 4", str(caught.exception))
        self.assertNotIn("t1_runner", str(caught.exception))


if __name__ == "__main__":
    unittest.main()
