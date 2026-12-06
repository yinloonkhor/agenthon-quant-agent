"""4_13: the backtests refuse a confidence level where the exceedance rate belongs."""
import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from helpers import risk  # noqa: E402


class TestRateGuard(unittest.TestCase):
    def test_a_confidence_level_is_refused(self) -> None:
        with self.assertRaises(ValueError) as caught:
            risk.kupiec_pof(250, 3, 0.99)
        self.assertIn("1 - confidence", str(caught.exception))
        with self.assertRaises(ValueError):
            risk.christoffersen([0, 1, 0, 0, 1, 0], 0.95)

    def test_a_rate_still_works(self) -> None:
        lr, p_value = risk.kupiec_pof(250, 3, 0.01)
        self.assertGreaterEqual(lr, 0.0)
        self.assertTrue(0.0 <= p_value <= 1.0)


if __name__ == "__main__":
    unittest.main()
