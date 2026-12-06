"""4_12 tests: intraday and ACT/365.25 day counts, point key-rate bumps, curve interpolation, FX implied rates and
business-day / month arithmetic. Each check is against a hand-computed value or a second implementation."""
from __future__ import annotations

import datetime as dt
import math
import pathlib
import sys
import unittest

try:
    import numpy as np
    import scipy  # noqa: F401
    HAVE_STACK = True
except ImportError:
    HAVE_STACK = False

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))


@unittest.skipUnless(HAVE_STACK, "needs the agent image")
class TestYearFraction412(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from helpers import fixed_income
        cls.fi = fixed_income

    def test_act_365_25(self):
        self.assertEqual(self.fi.year_fraction("2024-01-01", "2024-07-01", "ACT/365.25"), 182 / 365.25)
        self.assertEqual(self.fi.year_fraction("2020-01-01", "2024-01-01", "act/365.25"), 4.0)  # 1461 days

    def test_intraday_is_exact_elapsed_time(self):
        yf = self.fi.year_fraction
        a, b = "2024-03-01T09:30:00", "2024-03-04T16:00:00"  # 3 days 6.5 hours
        days = 3 + 6.5 / 24
        for conv, basis in (("ACT/360", 360), ("ACT/365F", 365), ("ACT/365", 365), ("ACT/365.25", 365.25)):
            self.assertAlmostEqual(yf(a, b, conv, intraday=True), days / basis, places=15)
            self.assertEqual(yf(a, b, conv), 3 / basis)  # default: whole dates, as before
        # datetime objects, pandas Timestamps and numpy datetime64 agree
        import pandas as pd
        d1, d2 = dt.datetime(2024, 3, 1, 9, 30), dt.datetime(2024, 3, 4, 16, 0)
        self.assertAlmostEqual(yf(d1, d2, "ACT/365F", intraday=True), days / 365, places=15)
        self.assertAlmostEqual(yf(pd.Timestamp(d1), pd.Timestamp(d2), "ACT/365F", intraday=True), days / 365, places=15)
        self.assertAlmostEqual(yf(np.datetime64(d1), np.datetime64(d2), "ACT/365F", intraday=True), days / 365,
                               places=15)
        # pure dates: intraday changes nothing
        self.assertEqual(yf("2024-01-01", "2024-07-01", "ACT/360", intraday=True), 182 / 360)
        # timezone-aware inputs: elapsed time across zones (10:00 UTC to 12:00 at UTC+1 is 1 hour)
        utc, cet = dt.timezone.utc, dt.timezone(dt.timedelta(hours=1))
        self.assertAlmostEqual(yf(dt.datetime(2024, 1, 1, 10, tzinfo=utc), dt.datetime(2024, 1, 1, 12, tzinfo=cet),
                                  "ACT/365F", intraday=True), 1 / 24 / 365, places=16)
        with self.assertRaises(ValueError):
            yf(dt.datetime(2024, 1, 1, 10, tzinfo=utc), dt.datetime(2024, 1, 2), "ACT/360", intraday=True)

    def test_intraday_leaves_other_conventions_on_dates(self):
        yf = self.fi.year_fraction
        for conv in ("30/360 BOND", "30E/360", "30/360 US", "ACT/ACT ISDA"):
            self.assertEqual(yf("2024-01-15T08:00", "2024-03-31T17:00", conv, intraday=True),
                             yf("2024-01-15", "2024-03-31", conv))

    def test_bare_30_360_names_the_options(self):
        with self.assertRaises(ValueError) as caught:
            self.fi.year_fraction("2024-01-31", "2024-07-31", "30/360")
        msg = str(caught.exception)
        for option in ("30/360 BOND", "30/360 US", "30E/360", "ISDA bond basis"):
            self.assertIn(option, msg)
        for named in ("30/360 BOND", "30/360 US", "30E/360"):  # each named option is accepted
            self.fi.year_fraction("2024-01-31", "2024-07-31", named)


@unittest.skipUnless(HAVE_STACK, "needs the agent image")
class TestKeyRatePoint412(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from helpers import fixed_income
        cls.fi = fixed_income

    def test_point_bump_only_at_the_node(self):
        times, keys = [1, 2, 3.5, 5, 7.5, 10], [1, 2, 5, 10, 30]
        np.testing.assert_array_equal(self.fi.key_rate_bump(times, keys, 2, 1e-4, shape="point"),
                                      [0, 0, 0, 1e-4, 0, 0])
        np.testing.assert_array_equal(self.fi.key_rate_bump(times, keys, -1, 1.0, shape="point"), np.zeros(6))
        np.testing.assert_array_equal(self.fi.key_rate_bump([0.5, 1.0], keys, 0, 1.0, shape="point"), [0, 1])
        # default unchanged: triangular
        np.testing.assert_array_equal(self.fi.key_rate_bump(times, keys, 2, 1.0),
                                      self.fi.key_rate_bump(times, keys, 2, 1.0, shape="triangular"))
        # on a curve whose nodes are the key tenors, point and triangular agree at the nodes
        np.testing.assert_array_equal(self.fi.key_rate_bump(keys, keys, 3, 1.0, shape="point"),
                                      self.fi.key_rate_bump(keys, keys, 3, 1.0))
        with self.assertRaises(ValueError):
            self.fi.key_rate_bump(times, keys, 2, 1.0, shape="box")


@unittest.skipUnless(HAVE_STACK, "needs the agent image")
class TestInterpCurve412(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from helpers import fixed_income
        cls.fi = fixed_income

    def test_nodes_are_reproduced(self):
        tn, zn = np.array([0.5, 1, 2, 5]), np.array([0.03, 0.032, 0.035, 0.04])
        for method in ("linear_zero", "log_linear_df", "linear_df"):
            for c in ("continuous", "simple", 2):
                z, d = self.fi.interp_curve(tn, zn, tn, "zero", method, c)
                np.testing.assert_allclose(z, zn, rtol=1e-12)
                np.testing.assert_allclose(d, self.fi.discount_factor(zn, tn, c), rtol=1e-14)
                z2, d2 = self.fi.interp_curve(tn, d, tn, "df", method, c)  # the same curve given as DFs
                np.testing.assert_allclose(z2, zn, rtol=1e-12)

    def test_hand_computed_midpoints(self):
        tn, zn = [1.0, 3.0], [0.02, 0.04]
        # linear zero at t = 2: 0.03, DF exp(-0.06)
        z, d = self.fi.interp_curve(tn, zn, 2.0, "zero", "linear_zero", "continuous")
        self.assertAlmostEqual(z, 0.03, places=15)
        self.assertAlmostEqual(d, math.exp(-0.06), places=15)
        # log-linear DF at t = 2: log DF = (-0.02 - 0.12) / 2 = -0.07, zero 0.035 (continuous)
        z, d = self.fi.interp_curve(tn, zn, 2.0, "zero", "log_linear_df", "continuous")
        self.assertAlmostEqual(d, math.exp(-0.07), places=15)
        self.assertAlmostEqual(z, 0.035, places=15)
        # linear DF at t = 2: (e^-0.02 + e^-0.12) / 2; annual compounding zero rate from it
        z, d = self.fi.interp_curve(tn, zn, 2.0, "zero", "linear_df", "continuous")
        dd = (math.exp(-0.02) + math.exp(-0.12)) / 2
        self.assertAlmostEqual(d, dd, places=15)
        self.assertAlmostEqual(z, -math.log(dd) / 2, places=14)
        dfs = [1 / 1.02, 1 / 1.04 ** 3]  # annual compounding nodes 2% and 4%
        z, d = self.fi.interp_curve(tn, dfs, 2.0, "df", "linear_df", 1)
        dd = (dfs[0] + dfs[1]) / 2
        self.assertAlmostEqual(d, dd, places=15)
        self.assertAlmostEqual(z, dd ** -0.5 - 1, places=14)

    def test_flat_zero_extrapolation_and_shapes(self):
        tn, zn = [1.0, 2.0, 5.0], [0.03, 0.035, 0.04]
        for method in ("linear_zero", "log_linear_df", "linear_df"):
            z, d = self.fi.interp_curve(tn, zn, [0.0, 0.25, 7.0, 10.0], "zero", method, "simple")
            np.testing.assert_allclose(z, [0.03, 0.03, 0.04, 0.04], rtol=1e-14)
            np.testing.assert_allclose(d, [1.0, 1 / (1 + 0.03 * 0.25), 1 / 1.28, 1 / 1.4], rtol=1e-14)
            z, d = self.fi.interp_curve(tn, zn, [[1.5, 3.0]], "zero", method, "simple")
            self.assertEqual(z.shape, (1, 2))
            self.assertEqual(d.shape, (1, 2))
        self.assertIsInstance(self.fi.interp_curve(tn, zn, 1.5, "zero", "linear_zero", 2)[0], float)

    def test_bad_inputs(self):
        with self.assertRaises(ValueError):
            self.fi.interp_curve([0.0, 1.0], [1.0, 0.97], 0.5, "df", "log_linear_df", "continuous")  # t = 0 node
        with self.assertRaises(ValueError):
            self.fi.interp_curve([1.0, 2.0], [0.03, 0.04], 0.5, "zero", "cubic", "continuous")
        with self.assertRaises(ValueError):
            self.fi.interp_curve([1.0, 2.0], [0.03, 0.04], 0.5, "par", "linear_zero", "continuous")
        with self.assertRaises(ValueError):
            self.fi.interp_curve([2.0, 1.0], [0.03, 0.04], 0.5, "zero", "linear_zero", "continuous")
        with self.assertRaises(ValueError):
            self.fi.interp_curve([1.0, 2.0], [0.03, 0.04], 0.5, "zero", "linear_zero", "weekly")


@unittest.skipUnless(HAVE_STACK, "needs the agent image")
class TestFxImpliedRate412(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from helpers import fx
        cls.fx = fx

    def test_round_trip_with_fx_forward(self):
        S, rd, rf, td, tf = 1.10, 0.05, 0.03, 182 / 360, 182 / 365
        for c in ("simple", "continuous"):
            F = self.fx.fx_forward(S, rd, rf, td, tf, c)
            self.assertAlmostEqual(self.fx.fx_implied_rate(S, F, rf, td, tf, "dom", c), rd, places=14)
            self.assertAlmostEqual(self.fx.fx_implied_rate(S, F, rd, td, tf, "for", c), rf, places=14)

    def test_hand_computed(self):
        # simple: F = S (1 + rd t) / (1 + rf t) -> rd = ((F / S)(1 + rf t) - 1) / t
        S, F, rf, t = 150.0, 148.0, 0.05, 0.5
        self.assertAlmostEqual(self.fx.fx_implied_rate(S, F, rf, t, t, "dom", "simple"),
                               ((F / S) * (1 + rf * t) - 1) / t, places=14)
        # continuous: rf = rd - ln(F / S) / t
        self.assertAlmostEqual(self.fx.fx_implied_rate(S, F, 0.001, t, t, "for", "continuous"),
                               0.001 - math.log(F / S) / t, places=14)

    def test_bad_inputs(self):
        for args in ((1.1, 1.11, 0.03, 0.5, 0.5, "quote", "simple"), (1.1, 1.11, 0.03, 0.5, 0.5, "dom", "annual"),
                     (-1.1, 1.11, 0.03, 0.5, 0.5, "dom", "simple"), (1.1, 1.11, 0.03, 0.0, 0.5, "dom", "simple")):
            with self.assertRaises(ValueError):
                self.fx.fx_implied_rate(*args)


@unittest.skipUnless(HAVE_STACK, "needs the agent image")
class TestDateArithmetic412(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from helpers import fixed_income
        cls.fi = fixed_income

    def test_business_days_match_numpy_busday_offset(self):
        holidays = ["2024-12-25", "2024-12-26", "2025-01-01"]
        start = dt.date(2024, 12, 15)
        for weekend, mask in (((5, 6), "1111100"), ((4, 5), "1111001")):
            for k in range(30):
                d = start + dt.timedelta(days=k)
                for n in (-7, -1, 1, 2, 5, 12):
                    ours = self.fi.add_business_days(d, n, holidays, weekend)
                    # Excel WORKDAY semantics: d is not counted, so roll a holiday start backward for n > 0
                    theirs = np.busday_offset(np.datetime64(d), n, roll="backward" if n > 0 else "forward",
                                              weekmask=mask, holidays=holidays).item()
                    self.assertEqual(ours, theirs, (d, n, weekend))

    def test_business_days_hand_cases(self):
        f = self.fi.add_business_days
        self.assertEqual(f("2024-06-07", 1), dt.date(2024, 6, 10))  # Friday + 1 = Monday
        self.assertEqual(f("2024-06-08", 1), dt.date(2024, 6, 10))  # Saturday + 1 = Monday
        self.assertEqual(f("2024-06-08", -1), dt.date(2024, 6, 7))  # Saturday - 1 = Friday
        self.assertEqual(f("2024-06-08", 0), dt.date(2024, 6, 8))
        self.assertEqual(f("2024-12-24", 2, holidays=["2024-12-25", "2024-12-26"]), dt.date(2024, 12, 30))
        with self.assertRaises(ValueError):
            f("2024-06-07", 1.5)
        with self.assertRaises(ValueError):
            f("2024-06-07", 1, weekend=(7,))

    def test_add_months_unadjusted_matches_pandas(self):
        import pandas as pd
        for d in pd.date_range("2023-01-25", "2024-12-31", freq="D"):
            for m in (-13, -1, 1, 3, 6, 12, 25):
                ours = self.fi.add_months(d, m, "none")
                self.assertEqual(ours, (d + pd.DateOffset(months=m)).date(), (d, m))
                if d.is_month_end:  # eom: month end to month end
                    self.assertEqual(self.fi.add_months(d, m, "none", eom=True),
                                     (d + pd.offsets.MonthEnd(m)).date(), (d, m))

    def test_add_months_rolls(self):
        f = self.fi.add_months
        self.assertEqual(f("2024-01-31", 1, "none"), dt.date(2024, 2, 29))
        self.assertEqual(f("2024-02-29", 1, "none", eom=True), dt.date(2024, 3, 31))
        self.assertEqual(f("2024-02-29", 1, "none"), dt.date(2024, 3, 29))
        self.assertEqual(f("2024-02-29", 12, "none"), dt.date(2025, 2, 28))
        # 2024-05-31 + 3 months = 2024-08-31, a Saturday
        self.assertEqual(f("2024-05-31", 3, "following"), dt.date(2024, 9, 2))
        self.assertEqual(f("2024-05-31", 3, "modified_following"), dt.date(2024, 8, 30))
        self.assertEqual(f("2024-05-31", 3, "preceding"), dt.date(2024, 8, 30))
        self.assertEqual(f("2024-04-01", 2, "modified_preceding"), dt.date(2024, 6, 3))  # Saturday 1 June
        self.assertEqual(f("2024-04-01", 2, "following"), dt.date(2024, 6, 3))
        self.assertEqual(f("2024-04-15", 2, "modified_following", holidays=["2024-06-17"]), dt.date(2024, 6, 18))
        self.assertEqual(f("2024-04-30", 1, "modified_following", eom=True), dt.date(2024, 5, 31))
        with self.assertRaises(ValueError):
            f("2024-01-31", 1, "nearest")
        with self.assertRaises(ValueError):
            f("2024-01-31", 0.5, "none")


@unittest.skipUnless(HAVE_STACK, "needs the agent image")
class TestCards412(unittest.TestCase):
    def test_new_functions_show_returns(self):
        import helpers
        fixed, fx = helpers.index("fixed_income"), helpers.index("fx")
        self.assertIn("Returns (zero_rates, dfs) at t", fixed)
        self.assertIn("add_business_days(d, n, holidays=(), weekend=(5, 6))", fixed)
        self.assertIn("Returns a datetime.date", fixed)
        self.assertIn("Returns the implied rate as a float", fx)


if __name__ == "__main__":
    unittest.main()
