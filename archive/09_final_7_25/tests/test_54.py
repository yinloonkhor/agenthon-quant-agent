"""5_4: a failed run names the script's failing line before a long exception message, and says when the same error
comes back after an edit; scripts' json.dump accepts numpy values; a saved fit that did not converge holds finish."""
from __future__ import annotations

import json
import pathlib
import sys
import tempfile
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import support  # noqa: E402
import tools  # noqa: E402

try:
    import numpy  # noqa: F401
    import pandas  # noqa: F401

    HAVE_PANDAS = True
except ImportError:
    HAVE_PANDAS = False


def cap_tail(text: str, limit: int = 1500) -> str:
    """As solve.cap_text: the first fifth and the tail of a long observation."""
    if len(text) <= limit:
        return text
    return text[:limit // 5] + "\n...[cut]...\n" + text[-(limit - limit // 5):]


class ToolsCase(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = pathlib.Path(self.tmp.name)
        (self.root / "task").mkdir()
        self.fns = tools.make_tools(self.root / "task", self.root, 60)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def failure(self, name: str) -> str:
        with self.assertRaises(tools.ScriptFailed) as caught:
            self.fns["run_file"](name)
        return str(caught.exception)


@unittest.skipUnless(HAVE_PANDAS, "needs pandas")
class LongErrorMessage(ToolsCase):
    SCRIPT = ("import pandas as pd\nprint('loaded')\nbad = ['x' * 1200]\nstamps = pd.to_datetime(bad)\n"
              "print('never')\n")

    def test_failing_line_comes_before_a_cut_message(self) -> None:
        self.fns["write_file"]("s.py", self.SCRIPT)
        err = self.failure("s.py")
        self.assertIn("FAILED AT s.py line 4: stamps = pd.to_datetime(bad) (", err)
        self.assertIn("characters of the message cut", err)
        self.assertNotIn("x" * 400, err)
        shown = cap_tail("wrote s.py (5 lines)\n--- run of s.py failed ---\nERROR: " + err)
        self.assertIn("FAILED AT s.py line 4", shown)  # survives the observation cut
        last = err.splitlines()[-1]
        self.assertLess(len(last), 400)
        self.assertIn("loaded", err)  # the printed output is kept

    def test_short_message_is_unchanged(self) -> None:
        self.fns["write_file"]("s.py", "import pandas as pd\ndf = pd.DataFrame({'a': [1]})\nprint(df['b'])\n")
        err = self.failure("s.py")
        self.assertNotIn("FAILED AT", err)
        self.assertIn("KeyError: 'b'", err)
        self.assertIn("line 3", err)


class RepeatedError(ToolsCase):
    def test_same_error_after_an_edit_is_named(self) -> None:
        self.fns["write_file"]("s.py", "x = 1\ny = [1, 2]\nz = y[5]\n")
        first = self.failure("s.py")
        self.assertNotIn("same error as before", first)
        self.fns["edit_file"]("s.py", "x = 1", "x = 2")
        second = self.failure("s.py")
        self.assertIn("same error as before at line 3: your edit did not reach the cause", second)
        third = self.failure("s.py")  # rerun unchanged: no edit to judge
        self.assertNotIn("same error as before", third)

    def test_a_different_error_is_not_a_repeat(self) -> None:
        self.fns["write_file"]("s.py", "y = [1, 2]\nz = y[5]\n")
        self.failure("s.py")
        self.fns["edit_file"]("s.py", "z = y[5]", "z = y['a']")
        self.assertNotIn("same error as before", self.failure("s.py"))  # TypeError now, not IndexError

    def test_a_success_in_between_resets(self) -> None:
        self.fns["write_file"]("s.py", "y = [1, 2]\nz = y[5]\n")
        self.failure("s.py")
        self.fns["write_file"]("s.py", "y = [1, 2]\nz = y[1]\n")
        self.fns["run_file"]("s.py")
        self.fns["write_file"]("s.py", "y = [1, 2]\nz = y[7]\n")
        self.assertNotIn("same error as before", self.failure("s.py"))

    def test_moved_line_with_same_code_is_a_repeat(self) -> None:
        self.fns["write_file"]("s.py", "y = [1, 2]\nz = y[5]\n")
        self.failure("s.py")
        self.fns["edit_file"]("s.py", "y = [1, 2]", "y = [1, 2]\nw = 0")
        self.assertIn("same error as before at line 3", self.failure("s.py"))


@unittest.skipUnless(HAVE_PANDAS, "needs numpy")
class NumpyJson(ToolsCase):
    def test_numpy_values_dump(self) -> None:
        self.fns["write_file"]("s.py", (
            "import json, math\nimport numpy as np\n"
            "d = {'b': np.bool_(True), 'i': np.int64(3), 'f': np.float32(1.5), 'a': np.array([[1, 2], [3, 4]]),\n"
            "     'n': np.float64('nan'), 'm': np.float32('nan'), 'p': [np.bool_(False)], 'plain': 1.25}\n"
            "with open('o.json', 'w') as fh:\n    json.dump(d, fh)\n"
            "print(json.dumps(d, sort_keys=True))\n"
            "class Sub(json.JSONEncoder):\n    pass\n"
            "print(json.dumps({'k': np.int32(7)}, cls=Sub))\n"
            "try:\n    json.dumps({'s': {1, 2}})\nexcept TypeError as exc:\n    print('still refused:', type(exc).__name__)\n"))
        out = self.fns["run_file"]("s.py")
        self.assertIn('"a": [[1, 2], [3, 4]], "b": true, "f": 1.5, "i": 3, "m": NaN, "n": NaN, "p": [false], '
                      '"plain": 1.25', out)
        self.assertIn('{"k": 7}', out)
        self.assertIn("still refused: TypeError", out)
        saved = json.loads((self.root / "o.json").read_text())
        self.assertIs(saved["b"], True)
        self.assertEqual(saved["a"], [[1, 2], [3, 4]])

    def test_plain_output_unchanged(self) -> None:
        self.fns["write_file"]("s.py", "import json\nprint(json.dumps({'a': [1, 2.5, None, True, 'x'], 'b': "
                                       "float('inf')}))\n")
        self.assertIn('{"a": [1, 2.5, null, true, "x"], "b": Infinity}', self.fns["run_file"]("s.py"))


class Convergence(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = pathlib.Path(self.tmp.name)
        self.task = self.root / "task"
        (self.task / "data").mkdir(parents=True)
        (self.task / "data" / "params.json").write_text(json.dumps({"als_max_iter": 200, "als_tol": 1e-6,
                                                                    "solver": {"maxiter": 50}}))
        self.out = self.root / "out"
        self.out.mkdir()

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def problems(self, data: dict) -> list[str]:
        (self.out / "solution.json").write_text(json.dumps(data))
        return support.output_problems(self.out, "Save `/app/output/solution.json`.", frozenset(), self.task)

    def test_converged_false_holds(self) -> None:
        found = self.problems({"intermediates": {"als_converged": {"value": False}, "r2": 0.4}})
        self.assertIn("solution.json: intermediates.als_converged is False — the fit did not converge; check the "
                      "stopping rule (test the change in the objective) before finishing", found)
        self.assertTrue(support.holds_finish(found[0]))

    def test_iterations_at_the_limit_hold(self) -> None:
        found = [p for p in self.problems({"als_iterations": 200, "n_iter": 50, "max_iter": 200}) if "converge" in p]
        self.assertEqual(len(found), 2)
        self.assertTrue(all(support.holds_finish(p) for p in found))
        self.assertIn("als_iterations is 200, the als_max_iter limit", found[0])

    def test_conservative(self) -> None:
        for data in ({"converged": True, "als_iterations": 18},
                     {"not_converged": False, "n_nonconverged": 0},
                     {"max_iter": 200, "max_iterations": 50, "iterations_limit": 200},
                     {"converged": "true", "convergence": False, "n_iter": 199}):
            self.assertFalse([p for p in self.problems(data) if "converge" in p], data)

    def test_no_params_no_iteration_finding(self) -> None:
        self.assertEqual(support.convergence_problems("a.json", {"n_iter": 200}, {}), [])
        self.assertEqual(len(support.convergence_problems("a.json", {"fit": {"converged": "False"}}, {})), 1)


if __name__ == "__main__":
    unittest.main()
