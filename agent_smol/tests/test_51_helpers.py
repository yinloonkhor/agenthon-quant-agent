"""5_1 convention helpers: OU half-life in steps, date-range filter with whole-day end, earliest argmax/argmin,
walk-forward alignment, a fixed session grid, and word tokens / lexicon score."""
import datetime
import math
import pathlib
import sys
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import helpers  # noqa: E402
from helpers import data, processes, regression  # noqa: E402


class TestOuHalfLifeSteps(unittest.TestCase):
    def test_half_life_steps_on_simulated_path(self) -> None:
        dt, kappa = 1 / 252, 5.0
        z = np.random.default_rng(1).standard_normal(20000)
        x = processes.ou_paths_exact(0.0, kappa, 0.0, 0.1, dt, z)
        fit = processes.ou_fit(x, dt, "exact", 2)
        self.assertAlmostEqual(fit["half_life_steps"], fit["half_life"] / dt, places=9)
        # true half-life: ln2/5 years = 34.9 daily steps
        self.assertLess(abs(fit["half_life_steps"] - math.log(2) / kappa * 252) / 34.9, 0.25)
        # same series with dt=1: kappa per step, half_life equals half_life_steps
        per_step = processes.ou_fit(x, 1.0, "exact", 2)
        self.assertAlmostEqual(per_step["half_life"], fit["half_life_steps"], places=6)
        self.assertAlmostEqual(per_step["half_life_steps"], fit["half_life_steps"], places=6)

    def test_nan_cases_carry_the_key(self) -> None:
        walk = np.cumsum(np.ones(50))
        self.assertTrue(math.isnan(processes.ou_fit(walk ** 2, 0.1, "exact", 2)["half_life_steps"]))
        out = processes.ou_fit(walk ** 2, 0.1, "exact", 2, nan_outside=False)
        self.assertIn("half_life_steps", out)

    def test_listing_states_the_unit(self) -> None:
        line = next(l for l in helpers.index("processes").splitlines() if l.strip().startswith("ou_fit("))
        self.assertIn("half_life_steps", line)
        self.assertIn("dt's time unit", line)


class TestDateRangeFilter(unittest.TestCase):
    def setUp(self) -> None:
        self.df = pd.DataFrame({"ts": ["2024-03-31 15:59", "2024-03-29 10:00", "2024-04-01 00:00",
                                       "2024-03-31 00:00", "bad"], "v": [1, 2, 3, 4, 5]})

    def test_date_only_end_includes_the_day(self) -> None:
        out = data.date_range_filter(self.df, "ts", "2024-03-29", "2024-03-31")
        self.assertEqual(out["v"].tolist(), [2, 4, 1])
        out = data.date_range_filter(self.df, "ts", "2024-03-29", "2024-03-31", end_inclusive_day=False)
        self.assertEqual(out["v"].tolist(), [2, 4])
        out = data.date_range_filter(self.df, "ts", "2024-03-29 10:00", datetime.date(2024, 3, 31))
        self.assertEqual(out["v"].tolist(), [2, 4, 1])
        out = data.date_range_filter(self.df, "ts", None, "2024-03-31 12:00")
        self.assertEqual(out["v"].tolist(), [2, 4])
        out = data.date_range_filter(self.df, "ts", "2024-03-30")
        self.assertEqual(out["v"].tolist(), [4, 1, 3])

    def test_tz_aware_strings(self) -> None:
        df = pd.DataFrame({"ts": ["2024-03-31T23:30:00-04:00", "2024-03-31T09:30:00-04:00",
                                  "2024-04-01T09:30:00-04:00"], "v": [1, 2, 3]})
        out = data.date_range_filter(df, "ts", "2024-03-31", "2024-03-31")
        self.assertEqual(out["v"].tolist(), [2, 1])
        mixed = pd.DataFrame({"ts": ["2024-03-08T10:00:00-05:00", "2024-03-11T10:00:00-04:00"], "v": [1, 2]})
        out = data.date_range_filter(mixed, "ts", "2024-03-11", "2024-03-11", tz="America/New_York")
        self.assertEqual(out["v"].tolist(), [2])
        with self.assertRaises(ValueError):
            data.date_range_filter(pd.DataFrame({"ts": ["2024-01-01"]}), "ts", "2024-01-01T00:00:00+00:00")
        with self.assertRaises(ValueError):
            data.date_range_filter(df, "nope")


class TestEarliestExtremes(unittest.TestCase):
    def test_ties_go_to_earliest_date(self) -> None:
        vals = [0.3, 0.1 + 0.2, 0.2, 0.3]
        dates = ["2024-01-04", "2024-01-03", "2024-01-01", "2024-01-02"]
        d, v, n = data.argmax_earliest(vals, dates, decimals=10)
        self.assertEqual((d, n), (pd.Timestamp("2024-01-02"), 3))
        self.assertEqual(v, 0.3)
        d, v, n = data.argmax_earliest(vals, dates)  # float noise: 0.1 + 0.2 > 0.3
        self.assertEqual((d, n), (pd.Timestamp("2024-01-03"), 1))
        d, v, n = data.argmin_earliest(pd.Series([5.0, np.nan, 1.0, 1.0], index=pd.to_datetime(
            ["2024-01-04", "2024-01-01", "2024-01-03", "2024-01-02"])), None)
        self.assertEqual((d, v, n), (pd.Timestamp("2024-01-02"), 1.0, 2))
        with self.assertRaises(ValueError):
            data.argmax_earliest([1.0, 2.0], ["2024-01-01"])


class TestWalkForward(unittest.TestCase):
    def test_alignment(self) -> None:
        pairs = regression.walk_forward(6, 3)
        self.assertEqual([t for _, t in pairs], [3, 4, 5])
        rows = np.arange(6)
        for train, t in pairs:
            self.assertEqual(rows[train].tolist(), list(range(t - 3, t)))
            self.assertNotIn(t, rows[train])
        self.assertEqual(regression.walk_forward(6, 3, start=5), [(slice(2, 5), 5)])
        with self.assertRaises(ValueError):
            regression.walk_forward(6, 3, start=2)
        self.assertIn("pairs with the prediction made at row t", helpers.index("regression"))


class TestSessionGrid(unittest.TestCase):
    def test_grid(self) -> None:
        g = data.session_grid("2024-07-05")
        self.assertEqual(len(g), 390)
        self.assertEqual((g[0], g[-1]), (pd.Timestamp("2024-07-05 09:30"), pd.Timestamp("2024-07-05 15:59")))
        g = data.session_grid("2024-07-05", freq="5min", label="end", tz="America/New_York")
        self.assertEqual(len(g), 78)
        self.assertEqual(g[-1], pd.Timestamp("2024-07-05 16:00", tz="America/New_York"))
        self.assertEqual(g[0].hour * 60 + g[0].minute, 9 * 60 + 35)
        with self.assertRaises(ValueError):
            data.session_grid("2024-07-05", label="left")


class TestWords(unittest.TestCase):
    def test_tokens_and_score(self) -> None:
        self.assertEqual(data.word_tokens("Bullish! Don't sell $AAPL; 'great' well-known."),
                         ["bullish", "don't", "sell", "$aapl", "great", "well", "known"])
        self.assertEqual(data.word_tokens("Up!", lower=False), ["Up"])
        self.assertEqual(data.word_tokens(None), [])
        s = data.lexicon_score("Bullish!! Very bullish, not bearish. Weak?", ["bullish"], ["Bearish", "weak"])
        self.assertEqual(s, 0)
        self.assertEqual(data.lexicon_score("gain, gain; loss", {"gain"}, {"loss"}), 1)
        with self.assertRaises(ValueError):
            data.lexicon_score("x", "good", ["bad"])


if __name__ == "__main__":
    unittest.main()
