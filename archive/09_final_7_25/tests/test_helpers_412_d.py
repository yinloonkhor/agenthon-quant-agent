"""Tests for the cross-sectional and factor helpers in helpers/regression.py (pca, cs_zscore, quantile_buckets,
rank_ic, grs_test) and the parity helpers in helpers/options.py (parity_forward, otm_side), each against an
independent computation: numpy eigh, hand cases, scipy.stats, or an OLS identity."""
from __future__ import annotations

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


@unittest.skipUnless(HAVE_STACK, "needs numpy, scipy and pandas (present in the agent image)")
class TestPCA(unittest.TestCase):
    def setUp(self) -> None:
        from helpers import regression

        self.r = regression
        rng = np.random.default_rng(7)
        A = np.array([[1.0, 0.8, 0.5], [0.0, 0.6, -0.4], [0.0, 0.0, 0.3]])
        self.X = rng.standard_normal((300, 3)) @ A + np.array([1.0, -2.0, 0.5])

    def test_covariance_matches_numpy(self) -> None:
        out = self.r.pca(self.X)
        cov = np.cov(self.X, rowvar=False, ddof=1)
        vals = np.sort(np.linalg.eigvalsh(cov))[::-1]
        np.testing.assert_allclose(out["eigenvalues"], vals, rtol=1e-12)
        np.testing.assert_allclose(out["explained_ratio"], vals / vals.sum(), rtol=1e-12)
        V = out["loadings"]
        np.testing.assert_allclose(cov @ V, V * out["eigenvalues"], atol=1e-10)  # eigen-equation
        np.testing.assert_allclose(V.T @ V, np.eye(3), atol=1e-12)
        np.testing.assert_allclose(out["scores"], (self.X - self.X.mean(0)) @ V, atol=1e-12)
        np.testing.assert_allclose(np.var(out["scores"], axis=0, ddof=1), out["eigenvalues"], rtol=1e-10)
        for c in range(3):  # largest-|.| entry is positive
            self.assertGreater(V[np.argmax(np.abs(V[:, c])), c], 0)

    def test_correlation_and_ddof(self) -> None:
        out = self.r.pca(self.X, standardize=True, n_components=2)
        vals = np.sort(np.linalg.eigvalsh(np.corrcoef(self.X, rowvar=False)))[::-1]
        np.testing.assert_allclose(out["eigenvalues"], vals[:2], rtol=1e-12)
        self.assertAlmostEqual(out["explained_ratio"].sum(), vals[:2].sum() / 3.0, places=12)
        self.assertEqual(out["scores"].shape, (300, 2))
        mle = self.r.pca(self.X, ddof=0)
        np.testing.assert_allclose(mle["eigenvalues"], self.r.pca(self.X)["eigenvalues"] * 299 / 300, rtol=1e-12)

    def test_sign_rules(self) -> None:
        s = self.r.pca(self.X, sign_rule="sum_positive")["loadings"]
        self.assertTrue(np.all(s.sum(axis=0) > 0))
        out = self.r.pca(self.X, sign_rule=("corr_with_col", 2))
        for c in range(3):
            self.assertGreater(np.corrcoef(out["scores"][:, c], self.X[:, 2])[0, 1], 0)
        with self.assertRaises(ValueError):
            self.r.pca(self.X, sign_rule="bogus")

    def test_hand_case(self) -> None:  # two perfectly correlated columns: one component on (1, 1) / sqrt(2)
        X = np.array([[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]])
        out = self.r.pca(X)
        self.assertAlmostEqual(out["eigenvalues"][0], 2.0, places=12)  # var 1 each, cov 1 -> 2
        self.assertAlmostEqual(out["eigenvalues"][1], 0.0, places=12)
        np.testing.assert_allclose(out["loadings"][:, 0], [1 / math.sqrt(2)] * 2, atol=1e-12)


@unittest.skipUnless(HAVE_STACK, "needs numpy, scipy and pandas (present in the agent image)")
class TestCrossSection(unittest.TestCase):
    def setUp(self) -> None:
        from helpers import regression

        self.r = regression

    def test_cs_zscore_hand(self) -> None:
        df = pd.DataFrame({"date": [1, 1, 1, 2, 2, 3], "x": [1.0, 2.0, 3.0, 5.0, 5.0, 4.0],
                           "y": [0.0, np.nan, 4.0, 1.0, 3.0, np.nan]})
        z = self.r.cs_zscore(df, "date", ["x", "y"])
        s = math.sqrt(2 / 3)  # population std of 1, 2, 3
        np.testing.assert_allclose(z["x"].iloc[:3], [-1 / s, 0.0, 1 / s], rtol=1e-12)
        self.assertEqual(list(z["x"].iloc[3:]), [0.0, 0.0, 0.0])  # zero std and single obs -> zero_std
        np.testing.assert_allclose(z["y"].iloc[[0, 2, 3, 4]], [-1.0, 1.0, -1.0, 1.0], rtol=1e-12)
        self.assertTrue(np.isnan(z["y"].iloc[1]) and np.isnan(z["y"].iloc[5]))
        z1 = self.r.cs_zscore(df, "date", "x", ddof=1, zero_std=np.nan, clip=0.5, fill=-9.0)
        np.testing.assert_allclose(z1["x"].iloc[:3], [-0.5, 0.0, 0.5])
        self.assertEqual(list(z1["x"].iloc[3:]), [-9.0, -9.0, -9.0])
        with self.assertRaises(ValueError):
            self.r.cs_zscore(df, "day", "x")

    def test_cs_zscore_matches_pandas(self) -> None:
        rng = np.random.default_rng(1)
        df = pd.DataFrame({"d": np.repeat(np.arange(5), 20), "x": rng.standard_normal(100)})
        expect = df.groupby("d")["x"].transform(lambda s: (s - s.mean()) / s.std(ddof=1))
        np.testing.assert_allclose(self.r.cs_zscore(df, "d", "x", ddof=1)["x"], expect, rtol=1e-12)

    def test_quantile_buckets_formula(self) -> None:
        b = self.r.quantile_buckets([10.0, 30.0, 20.0, 50.0, 40.0], 3)
        # sorted ranks 0..4 -> floor(3 r / 5) + 1 = 1, 1, 2, 2, 3
        self.assertEqual(list(b), [1, 2, 1, 3, 2])
        ties = pd.Series([1.0, 1.0, 1.0, 1.0], index=list("abcd"))
        self.assertEqual(list(self.r.quantile_buckets(ties, 2, tiebreak=[4, 3, 2, 1])), [2, 2, 1, 1])
        self.assertEqual(list(self.r.quantile_buckets(ties, 2)), [1, 1, 2, 2])
        self.assertEqual(list(self.r.quantile_buckets(ties, 2).index), list("abcd"))

    def test_quantile_buckets_groups_nan_qcut(self) -> None:
        vals = pd.Series([3.0, np.nan, 1.0, 2.0, 9.0, 7.0, 8.0, 6.0])
        by = ["a", "a", "a", "a", "b", "b", "b", "b"]
        b = self.r.quantile_buckets(vals, 2, by=by)
        self.assertTrue(pd.isna(b.iloc[1]))
        self.assertEqual([int(x) for x in b.drop(1)], [2, 1, 1, 2, 1, 2, 1])  # a: N=3, floor(2r/3)+1 = 1,1,2
        rng = np.random.default_rng(3)
        x = pd.Series(rng.standard_normal(40))
        q = self.r.quantile_buckets(x, 4, method="qcut")
        np.testing.assert_array_equal(q.to_numpy(int), pd.qcut(x, 4, labels=False).to_numpy() + 1)
        np.testing.assert_array_equal(q.to_numpy(int), self.r.quantile_buckets(x, 4).to_numpy(int))  # no ties
        with self.assertRaises(ValueError):
            self.r.quantile_buckets(x, 4, method="qcut", tiebreak=np.arange(40))

    def test_rank_ic(self) -> None:
        from scipy.stats import spearmanr, pearsonr

        rng = np.random.default_rng(5)
        n, d = 30, 6
        by = np.repeat(np.arange(d), n)
        sig = rng.standard_normal(n * d)
        tgt = 0.3 * sig + rng.standard_normal(n * d)
        sig[3] = sig[4]  # a tie -> average ranks
        out = self.r.rank_ic(sig, tgt, by)
        expect = np.array([spearmanr(sig[by == k], tgt[by == k])[0] for k in range(d)])
        np.testing.assert_allclose(out["ic"].to_numpy(), expect, rtol=1e-12)
        self.assertAlmostEqual(out["mean"], expect.mean(), places=12)
        self.assertAlmostEqual(out["std"], expect.std(ddof=1), places=12)
        self.assertAlmostEqual(out["ir"], expect.mean() / expect.std(ddof=1), places=12)
        p = self.r.rank_ic(sig, tgt, by, method="pearson")["ic"]
        self.assertAlmostEqual(p.iloc[0], pearsonr(sig[:n], tgt[:n])[0], places=12)

    def test_rank_ic_degenerate(self) -> None:
        out = self.r.rank_ic([1, 2, 3, 5, 5, 5, 1, 2], [3, 1, 2, 1, 2, 3, 1, np.nan], ["x"] * 3 + ["y"] * 3 + ["z"] * 2)
        self.assertAlmostEqual(out["ic"]["x"], -0.5, places=12)  # ranks (1,2,3) vs (3,1,2)
        self.assertTrue(np.isnan(out["ic"]["y"]))  # constant signal
        self.assertTrue(np.isnan(out["ic"]["z"]))  # one complete pair < min_n
        self.assertEqual(out["n"], 1)
        self.assertTrue(np.isnan(out["std"]) and np.isnan(out["ir"]))


@unittest.skipUnless(HAVE_STACK, "needs numpy, scipy and pandas (present in the agent image)")
class TestGRS(unittest.TestCase):
    def setUp(self) -> None:
        from helpers import regression

        self.r = regression
        rng = np.random.default_rng(11)
        self.T = 120
        self.f = 0.005 + 0.04 * rng.standard_normal((self.T, 2))
        beta = np.array([[1.0, 0.2], [0.8, -0.3], [1.2, 0.5]])
        self.R = 0.002 + self.f @ beta.T + 0.02 * rng.standard_normal((self.T, 3))

    def _fit(self, R, f):
        fits = [self.r.ols(R[:, i], f, True, "classical") for i in range(R.shape[1])]
        return np.array([x["params"][0] for x in fits]), np.column_stack([x["resid"] for x in fits]), fits

    def test_single_asset_is_t_squared(self) -> None:  # N = 1, ML factor covariance: GRS = (classical alpha t)^2
        a, e, fits = self._fit(self.R[:, :1], self.f[:, 0])
        out = self.r.grs_test(a, e, self.f[:, 0])
        self.assertAlmostEqual(out["stat"], fits[0]["t"][0] ** 2, places=10)
        self.assertAlmostEqual(out["pvalue"], fits[0]["p_t"][0], places=10)
        self.assertEqual((out["df1"], out["df2"]), (1, self.T - 2))

    def test_hand_computation(self) -> None:
        a, e, _ = self._fit(self.R, self.f)
        T, N, L = self.T, 3, 2
        S = np.cov(e, rowvar=False, ddof=0)
        mu = self.f.mean(0)
        Om = np.cov(self.f, rowvar=False, ddof=1)
        # Cochrane / GRS (1989) unbiased-residual form, written differently: T/N (T-N-L)/(T-L-1) a' S_u^-1 a / (...)
        S_u = e.T @ e / (T - L - 1)
        hand = T / N * (T - N - L) / (T - L - 1) * (a @ np.linalg.inv(S_u) @ a) / (1 + mu @ np.linalg.inv(Om) @ mu)
        out = self.r.grs_test(a, e, self.f, factor_ddof=1)
        self.assertAlmostEqual(out["stat"], hand, places=10)
        from scipy.stats import f as fdist
        self.assertAlmostEqual(out["pvalue"], fdist.sf(hand, N, T - N - L), places=12)
        ml = self.r.grs_test(a, e, self.f)
        Om0 = np.cov(self.f, rowvar=False, ddof=0)
        expect = (T - N - L) / N * (a @ np.linalg.inv(S) @ a) / (1 + mu @ np.linalg.inv(Om0) @ mu)
        self.assertAlmostEqual(ml["stat"], expect, places=10)
        with self.assertRaises(ValueError):
            self.r.grs_test(a[:2], e, self.f)


@unittest.skipUnless(HAVE_STACK, "needs numpy and scipy (present in the agent image)")
class TestParity(unittest.TestCase):
    def setUp(self) -> None:
        from helpers import options

        self.o = options

    def test_parity_forward_recovers_bs_forward(self) -> None:
        S, T, r, q, sig = 100.0, 0.75, 0.04, 0.015, 0.25
        D, F = math.exp(-r * T), S * math.exp((r - q) * T)
        K = np.array([80.0, 100.0, 125.0])
        c, p = self.o.bs_price(S, K, T, r, sig, "call", q), self.o.bs_price(S, K, T, r, sig, "put", q)
        out = self.o.parity_forward(c, p, K, D)
        np.testing.assert_allclose(out["forward"], F, rtol=1e-12)
        self.assertIsNone(out["forward_bid"])
        self.assertIsNone(out["forward_ask"])

    def test_parity_forward_bounds_hand(self) -> None:
        out = self.o.parity_forward(5.0, 3.0, 100.0, 0.98, call_bid=4.9, call_ask=5.2, put_bid=2.8, put_ask=3.1)
        self.assertAlmostEqual(out["forward"], 100.0 + 2.0 / 0.98, places=12)
        self.assertAlmostEqual(out["forward_bid"], 100.0 + (4.9 - 3.1) / 0.98, places=12)
        self.assertAlmostEqual(out["forward_ask"], 100.0 + (5.2 - 2.8) / 0.98, places=12)
        self.assertLess(out["forward_bid"], out["forward"])
        self.assertLess(out["forward"], out["forward_ask"])
        with self.assertRaises(ValueError):
            self.o.parity_forward(5.0, 3.0, 100.0, 0.98, call_bid=4.9)
        with self.assertRaises(ValueError):
            self.o.parity_forward(5.0, 3.0, 100.0, -0.02)

    def test_otm_side(self) -> None:
        out = self.o.otm_side([90.0, 100.0, 110.0], 100.0)
        self.assertEqual(list(out), ["put", "call", "call"])
        self.assertEqual(list(self.o.otm_side([90.0, 100.0, 110.0], 100.0, at_forward="put")), ["put", "put", "call"])
        self.assertEqual(self.o.otm_side(100.0, 100.0, at_forward="both"), "both")
        self.assertEqual(self.o.otm_side(95.0, 100.0), "put")
        with self.assertRaises(ValueError):
            self.o.otm_side(95.0, 100.0, at_forward="atm")

    def test_kirk_unchanged_and_spot_forwards(self) -> None:  # K = 0 reduces Kirk to Margrabe on the forwards
        S1, S2, T, r, q1, q2 = 100.0, 95.0, 1.0, 0.03, 0.01, 0.02
        F1, F2 = S1 * math.exp((r - q1) * T), S2 * math.exp((r - q2) * T)
        kirk = self.o.kirk_spread(F1, F2, 0.0, T, r, 0.3, 0.2, 0.4)
        self.assertAlmostEqual(kirk, self.o.margrabe(S1, S2, T, 0.3, 0.2, 0.4, q1, q2), places=10)


if __name__ == "__main__":
    unittest.main()
