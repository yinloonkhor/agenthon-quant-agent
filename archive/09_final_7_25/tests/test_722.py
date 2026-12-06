"""7_22: the runner skips a variable larger than MAX_VAR_BYTES before pickling it."""
import pathlib
import sys
import tempfile
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import t1_runner  # noqa: E402


class CheapSize(unittest.TestCase):
    def test_sizes(self) -> None:
        import numpy as np
        import pandas as pd

        self.assertEqual(t1_runner._cheap_size(np.zeros(1000)), 8000)
        self.assertGreaterEqual(t1_runner._cheap_size(pd.DataFrame({"a": np.zeros(1000)})), 8000)
        self.assertEqual(t1_runner._cheap_size({"x": 1}), 0)

    def test_big_array_is_skipped_small_kept(self) -> None:
        import numpy as np

        big = np.zeros(t1_runner.MAX_VAR_BYTES // 8 + 10)
        with tempfile.TemporaryDirectory() as d:
            t1_runner.save_state({"big": big, "small": 3}, pathlib.Path(d), 0, "")
            g: dict = {}
            t1_runner.load_state(g, pathlib.Path(d))
        self.assertEqual(g.get("small"), 3)
        self.assertNotIn("big", g)


if __name__ == "__main__":
    unittest.main()
