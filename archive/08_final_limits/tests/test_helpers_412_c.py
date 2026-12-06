"""Tests for the 4_12 risk, performance and data helpers (multivariate EWMA, Euler volatility contributions, weighted
historical VaR/ES, Hill and GPD tail fits, EMA, intraday session filtering and OHLCV bars). Each checks an independent
reference: the univariate helper, pandas, scipy, a closed form or a hand case."""
from __future__ import annotations

import datetime
import math
import pathlib
import sys
import unittest

try:
    import numpy as np
    import pandas as pd
    import scipy  # noqa: F401
    HAVE_STACK = True
except ImportError:
    HAVE_STACK = False

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))


@unittest.skipUnless(HAVE_STACK, "needs the agent image")
class TestRisk412(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from helpers import risk
        cls.k = risk

    def test_ewma_covariance_diagonal_is_ewma_variance(self):
        rng = np.random.default_rng(1)
        r = rng.standard_normal((60, 3)) * [0.01, 0.02, 0.015]
        for init, uni in (("first_outer", "first_square"), ("sample", "sample")):
            for timing in ("ex_ante", "ex_post"):
                for demean in (False, True):
                    cov = self.k.ewma_covariance(r, 0.94, init, timing, demean=demean)
                    self.assertEqual(cov.shape, (61 if timing == "ex_ante" else 60, 3, 3))
                    for j in range(3):
                        np.testing.assert_allclose(cov[:, j, j], self.k.ewma_variance(r[:, j], 0.94, uni, timing,
                                                                                      demean=demean), rtol=1e-13)
        one = self.k.ewma_covariance(r[:, 0], 0.97, "first_outer", "ex_post")  # a single asset as a 1-D array
        np.testing.assert_allclose(one[:, 0, 0], self.k.ewma_variance(r[:, 0], 0.97, "first_square", "ex_post"))

    def test_ewma_covariance_off_diagonal_by_hand(self):
        r = np.array([[0.01, -0.02], [0.03, 0.01], [-0.01, 0.02]])
        lam = 0.9
        s = np.array([[1e-4, 2e-5], [2e-5, 4e-4]])
        expect = [s]
        for x in r:  # the closed-form unrolled recursion for element (0, 1)
            expect.append(lam * expect[-1] + (1 - lam) * np.outer(x, x))
        got = self.k.ewma_covariance(r, lam, s, "ex_ante")
        np.testing.assert_allclose(got, np.array(expect), rtol=1e-14)
        c01 = lam**3 * 2e-5 + (1 - lam) * (lam**2 * r[0, 0] * r[0, 1] + lam * r[1, 0] * r[1, 1] + r[2, 0] * r[2, 1])
        self.assertAlmostEqual(got[-1, 0, 1], c01, places=15)
        np.testing.assert_allclose(self.k.ewma_covariance(r, lam, "sample", "ex_ante")[0], np.cov(r.T, ddof=1))
        with self.assertRaises(ValueError):
            self.k.ewma_covariance(r, lam, "first_square", "ex_ante")
        with self.assertRaises(ValueError):
            self.k.ewma_covariance(r, lam, np.eye(3), "ex_ante")

    def test_euler_vol_contributions(self):
        rng = np.random.default_rng(2)
        a = rng.standard_normal((4, 4))
        cov = a @ a.T * 1e-3 + np.eye(4) * 1e-4
        w = np.array([0.4, 0.3, -0.1, 0.4])
        out = self.k.euler_vol_contributions(w, cov)
        vol = math.sqrt(w @ cov @ w)
        self.assertAlmostEqual(out["vol"], vol, places=14)
        self.assertAlmostEqual(out["component"].sum(), vol, places=14)
        self.assertAlmostEqual(out["percent"].sum(), 1.0, places=14)
        h = 1e-6  # marginal = d vol / d w_i by finite differences
        for i in range(4):
            e = np.eye(4)[i] * h
            fd = (math.sqrt((w + e) @ cov @ (w + e)) - math.sqrt((w - e) @ cov @ (w - e))) / (2 * h)
            self.assertAlmostEqual(out["marginal"][i], fd, places=8)
        two = self.k.euler_vol_contributions([1.0, 0.0], [[0.04, 0.01], [0.01, 0.09]])  # hand case: all in asset 0
        np.testing.assert_allclose(two["component"], [0.2, 0.0])
        np.testing.assert_allclose(two["marginal"], [0.2, 0.05])
        with self.assertRaises(ValueError):
            self.k.euler_vol_contributions([0.0, 0.0], np.eye(2))

    def test_age_weights(self):
        w = self.k.age_weights(5, 0.9)
        self.assertAlmostEqual(w.sum(), 1.0, places=15)
        expect = np.array([0.9**i * 0.1 / (1 - 0.9**5) for i in range(5)])[::-1]  # newest last
        np.testing.assert_allclose(w, expect, rtol=1e-14)
        self.assertGreater(w[-1], w[0])
        np.testing.assert_allclose(self.k.age_weights(4, 1.0), [0.25] * 4)
        with self.assertRaises(ValueError):
            self.k.age_weights(5, 1.2)

    def test_weighted_var_es_equal_weights_is_historical(self):
        rng = np.random.default_rng(3)
        for n in (20, 100, 250, 1000):
            losses = np.round(rng.standard_t(4, n) * 0.01, 4)  # rounding makes ties
            for alpha in (0.9, 0.95, 0.975, 0.99):
                var, es = self.k.weighted_var_es(losses, np.ones(n), alpha)
                self.assertEqual(var, self.k.historical_var(losses, alpha, "inverted_cdf", "losses"), (n, alpha))
                self.assertAlmostEqual(es, self.k.historical_es(losses, alpha, "losses", "at_or_above_var",
                                                                method="inverted_cdf"), places=14)
                if var == losses.max():  # nothing lies strictly above VaR
                    with self.assertRaises(ValueError):
                        self.k.weighted_var_es(losses, np.ones(n), alpha, "above_var")
                    continue
                var2, es2 = self.k.weighted_var_es(losses, self.k.age_weights(n, 1.0), alpha, "above_var")
                self.assertEqual(var2, var)
                self.assertAlmostEqual(es2, self.k.historical_es(losses, alpha, "losses", "above_var", var=var),
                                       places=14)

    def test_weighted_var_es_hand_case(self):
        losses = [3.0, 1.0, 4.0, 2.0]
        w = [0.1, 0.4, 0.3, 0.2]  # sorted losses 1, 2, 3, 4 with weights 0.4, 0.2, 0.1, 0.3 -> cdf 0.4, 0.6, 0.7, 1.0
        self.assertEqual(self.k.weighted_var_es(losses, w, 0.65)[0], 3.0)
        self.assertEqual(self.k.weighted_var_es(losses, w, 0.6)[0], 2.0)  # reached exactly
        var, es = self.k.weighted_var_es(losses, np.array(w) * 10, 0.65)  # weights are normalized
        self.assertAlmostEqual(es, (3 * 0.1 + 4 * 0.3) / 0.4, places=14)
        self.assertAlmostEqual(self.k.weighted_var_es(losses, w, 0.65, "above_var")[1], 4.0, places=14)
        self.assertAlmostEqual(self.k.weighted_var_es(losses, w, 0.65, "tail_average")[1],
                               (4 * 0.3 + 3 * 0.05) / 0.35, places=14)
        with self.assertRaises(ValueError):
            self.k.weighted_var_es(losses, w[:3], 0.65)

    def test_hill_estimator(self):
        x = [5.0, 1.0, 2.0, 8.0, 3.0, 0.5]
        xi, se = self.k.hill_estimator(x, 3)  # top 8, 5, 3 over X_(4) = 2
        expect = (math.log(8) + math.log(5) + math.log(3)) / 3 - math.log(2)
        self.assertAlmostEqual(xi, expect, places=15)
        self.assertAlmostEqual(se, expect / math.sqrt(3), places=15)
        xl, _ = self.k.hill_estimator([-v for v in x], 3, tail="lower")
        self.assertAlmostEqual(xl, expect, places=15)
        rng = np.random.default_rng(4)  # exact Pareto with tail index 2: xi = 0.5
        pareto = (1 - rng.random(200000)) ** (-1 / 2.0)
        xi, se = self.k.hill_estimator(pareto, 20000)
        self.assertLess(abs(xi - 0.5), 4 * se)
        with self.assertRaises(ValueError):
            self.k.hill_estimator(x, 6)

    def test_gpd_fit_matches_scipy_and_analytic_information(self):
        from scipy import stats
        rng = np.random.default_rng(5)
        for xi_true, beta_true in ((0.25, 1.5), (0.0, 0.8), (-0.2, 2.0)):
            y = stats.genpareto.rvs(xi_true, 0, beta_true, size=3000, random_state=rng)
            fit = self.k.gpd_fit(y)
            c, _, s = stats.genpareto.fit(y, floc=0)
            ll_scipy = float(stats.genpareto.logpdf(y, c, 0, s).sum())
            self.assertAlmostEqual(fit["loglik"], float(stats.genpareto.logpdf(y, fit["xi"], 0, fit["beta"]).sum()),
                                   places=6)
            self.assertGreaterEqual(fit["loglik"], ll_scipy - 1e-7)
            self.assertAlmostEqual(fit["xi"], c, delta=2e-3)
            self.assertAlmostEqual(fit["beta"], s, delta=2e-3 * s)
            # observed information from the analytic second derivatives of the GPD log-likelihood
            xi, b, n = fit["xi"], fit["beta"], len(y)
            a = y / (b + xi * y)
            cc = 1 / (b + xi * y)
            sl = np.log1p(xi * y / b)
            if abs(xi) > 1e-6:
                g_xi = sl.sum() / xi**2 - (1 + 1 / xi) * a.sum()
                g_b = -n / b + (xi + 1) / b * a.sum()
                self.assertLess(abs(g_xi), 1e-2)
                self.assertLess(abs(g_b), 1e-2)
                lxx = -2 / xi**3 * sl.sum() + 2 / xi**2 * a.sum() + (1 + 1 / xi) * (a * a).sum()
                lxb = -a.sum() / (xi * b) + (1 + 1 / xi) * (a * cc).sum()
                lbb = n / b**2 - (xi + 1) / b**2 * a.sum() - (xi + 1) / b * (a * cc).sum()
                cov = np.linalg.inv(-np.array([[lxx, lxb], [lxb, lbb]]))
                np.testing.assert_allclose(fit["cov"], cov, rtol=1e-4)
                self.assertAlmostEqual(fit["se_xi"], math.sqrt(cov[0, 0]), delta=1e-4 * math.sqrt(cov[0, 0]))
            # large-sample check against the expected information (1 + xi) / n [[1 + xi, -beta], [-beta, 2 beta^2]]
            se_xi_asym = math.sqrt((1 + xi) ** 2 / n)
            self.assertAlmostEqual(fit["se_xi"] / se_xi_asym, 1.0, delta=0.15)
            self.assertLess(abs(fit["xi"] - xi_true), 4 * fit["se_xi"])

    def test_ewma_variance_doc_mentions_alpha(self):
        self.assertIn("lam = 1 - alpha", self.k.ewma_variance.__doc__)


@unittest.skipUnless(HAVE_STACK, "needs the agent image")
class TestPerformance412(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from helpers import performance
        cls.k = performance

    def test_ema_first_matches_pandas(self):
        x = np.random.default_rng(6).standard_normal(50).cumsum() + 100
        for span in (3, 10, 20):
            np.testing.assert_allclose(self.k.ema(x, span=span),
                                       pd.Series(x).ewm(span=span, adjust=False).mean().to_numpy(), rtol=1e-13)
        np.testing.assert_allclose(self.k.ema(x, alpha=0.3), pd.Series(x).ewm(alpha=0.3, adjust=False).mean(),
                                   rtol=1e-13)

    def test_ema_sma_seed(self):
        x = [1.0, 2.0, 3.0, 4.0, 5.0, 4.0]
        y = self.k.ema(x, span=3, seed="sma")  # alpha = 0.5, y_2 = 2
        self.assertTrue(np.isnan(y[:2]).all())
        np.testing.assert_allclose(y[2:], [2.0, 3.0, 4.0, 4.0])
        with self.assertRaises(ValueError):
            self.k.ema(x, alpha=0.5, seed="sma")
        with self.assertRaises(ValueError):
            self.k.ema(x, span=3, alpha=0.5)
        with self.assertRaises(ValueError):
            self.k.ema(x, span=10, seed="sma")


@unittest.skipUnless(HAVE_STACK, "needs the agent image")
class TestData412(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from helpers import data
        cls.k = data
        times = pd.date_range("2024-03-04 09:00", "2024-03-04 16:30", freq="1min")
        times = times.append(pd.date_range("2024-03-05 09:30", "2024-03-05 12:00", freq="1min"))
        rng = np.random.default_rng(7)
        px = 100 + rng.standard_normal(len(times)).cumsum() * 0.05
        cls.df = pd.DataFrame({"ts": times, "open": px, "high": px + 0.03, "low": px - 0.04, "close": px + 0.01,
                               "volume": rng.integers(1, 100, len(times))})

    def test_session_filter_matches_between_time(self):
        for inclusive in ("both", "left", "right", "neither"):
            out, n = self.k.session_filter(self.df, "ts", "09:30", "16:00", inclusive=inclusive)
            ref = self.df.set_index("ts").between_time("09:30", "16:00", inclusive=inclusive)
            self.assertEqual(list(out["ts"]), list(ref.index))
            self.assertEqual(n, len(self.df) - len(ref))
        out, _ = self.k.session_filter(self.df, "ts", datetime.time(16, 0), datetime.time(9, 30), "neither")
        self.assertEqual(list(out["ts"]), list(self.df.set_index("ts").between_time("16:00", "09:30",
                                                                                     inclusive="neither").index))

    def test_session_filter_timezone(self):
        df = pd.DataFrame({"ts": pd.to_datetime(["2024-07-01 13:29", "2024-07-01 13:30", "2024-07-01 20:00",
                                                 "2024-07-01 20:01"]).tz_localize("UTC"), "x": range(4)})
        out, n = self.k.session_filter(df, "ts", "09:30", "16:00", tz="America/New_York")  # EDT = UTC-4
        self.assertEqual(list(out["x"]), [1, 2])
        self.assertEqual(n, 2)
        self.assertEqual(str(out["ts"].dt.tz), "UTC")  # the frame itself is unchanged
        with self.assertRaises(ValueError):
            self.k.session_filter(df.assign(ts=df["ts"].dt.tz_localize(None)), "ts", "09:30", "16:00",
                                  tz="America/New_York")

    def test_resample_ohlcv_hand_case(self):
        df = pd.DataFrame({"ts": pd.to_datetime(["2024-01-02 09:30", "2024-01-02 09:31", "2024-01-02 09:34",
                                                 "2024-01-02 09:35", "2024-01-02 09:46"]),
                           "open": [10, 11, 12, 13, 14.0], "high": [11, 12, 15, 14, 15.0], "low": [9, 10, 11, 12, 13.0],
                           "close": [11, 12, 13, 14, 14.5], "volume": [100, 200, 300, 400, 500]})
        bars = self.k.resample_ohlcv(df.iloc[::-1], "ts", "5min")  # unsorted input is fine
        self.assertEqual(list(bars["ts"]), list(pd.to_datetime(["2024-01-02 09:30", "2024-01-02 09:35",
                                                                "2024-01-02 09:45"])))  # empty 09:40 bin dropped
        self.assertEqual(list(bars["open"]), [10, 13, 14])
        self.assertEqual(list(bars["high"]), [15, 14, 15])
        self.assertEqual(list(bars["low"]), [9, 12, 13])
        self.assertEqual(list(bars["close"]), [13, 14, 14.5])
        self.assertEqual(list(bars["volume"]), [600, 400, 500])
        right = self.k.resample_ohlcv(df, "ts", "5min", label="right", closed="right")  # (09:30, 09:35] etc.
        self.assertEqual(list(right["ts"]), list(pd.to_datetime(["2024-01-02 09:30", "2024-01-02 09:35",
                                                                 "2024-01-02 09:50"])))
        self.assertEqual(list(right["volume"]), [100, 900, 500])
        kept = self.k.resample_ohlcv(df, "ts", "5min", drop_empty=False)
        self.assertEqual(len(kept), 4)
        no_vol = self.k.resample_ohlcv(df.drop(columns="volume"), "ts", "5min",
                                       columns=("open", "high", "low", "close", None))
        self.assertNotIn("volume", no_vol.columns)

    def test_resample_ohlcv_matches_groupby(self):
        bars = self.k.resample_ohlcv(self.df, "ts", "15min")
        key = self.df["ts"].dt.floor("15min")
        g = self.df.groupby(key)
        np.testing.assert_allclose(bars["open"], g["open"].first())
        np.testing.assert_allclose(bars["high"], g["high"].max())
        np.testing.assert_allclose(bars["low"], g["low"].min())
        np.testing.assert_allclose(bars["close"], g["close"].last())
        np.testing.assert_array_equal(bars["volume"], g["volume"].sum())

    def test_complete_days(self):
        session, _ = self.k.session_filter(self.df, "ts", "09:30", "16:00", inclusive="left")
        bars = self.k.resample_ohlcv(session, "ts", "5min")  # day 1: 78 bars; day 2 (to 12:00): 31 bars
        out, n = self.k.complete_days(bars, "ts", 78)
        self.assertEqual(len(out), 78)
        self.assertEqual(n, 31)
        self.assertTrue((out["ts"].dt.date == datetime.date(2024, 3, 4)).all())
