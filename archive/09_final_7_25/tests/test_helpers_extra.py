"""Tests for the second batch of helpers (fixed income, FX, regression, GARCH, processes, copulas, the new option, risk
and data functions). Each checks an independent reference: statsmodels, arch, scipy integration, exact identities
or Monte Carlo. QuantLib cross-checks are in test_helpers_quantlib.py."""
from __future__ import annotations

import math
import pathlib
import sys
import unittest

try:
    import numpy as np
    import scipy  # noqa: F401
    import pandas as pd
    HAVE_STACK = True
except ImportError:
    HAVE_STACK = False

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))


@unittest.skipUnless(HAVE_STACK, "needs the agent image")
class TestFixedIncome(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from helpers import fixed_income
        cls.k = fixed_income

    def test_day_counts(self):
        yf = self.k.year_fraction
        self.assertEqual(yf("2024-01-01", "2024-07-01", "ACT/360"), 182 / 360)
        self.assertEqual(yf("2024-01-01", "2024-07-01", "ACT/365F"), 182 / 365)
        self.assertAlmostEqual(yf("2023-07-01", "2024-07-01", "ACT/ACT ISDA"), 184 / 365 + 182 / 366, places=15)
        self.assertEqual(yf("2024-01-31", "2024-03-31", "30/360 BOND"), 60 / 360)  # D1 31->30, then D2 31->30
        self.assertEqual(yf("2024-01-15", "2024-03-31", "30/360 BOND"), 76 / 360)  # D1 < 30: D2 stays 31
        self.assertEqual(yf("2024-01-15", "2024-03-31", "30E/360"), 75 / 360)
        with self.assertRaises(ValueError):
            yf("2024-01-01", "2024-02-01", "ACT/366")

    def test_compounding_round_trip(self):
        for c in ("continuous", "simple", 1, 2, 12):
            df = self.k.discount_factor(0.045, 2.5, c)
            self.assertAlmostEqual(self.k.zero_rate(df, 2.5, c), 0.045, places=13)
        self.assertAlmostEqual(self.k.discount_factor(0.06, 1.5, 2), 1.03 ** -3, places=15)
        with self.assertRaises(ValueError):
            self.k.discount_factor(0.05, 1.0, "weekly")  # 4_12: annual/semiannual/quarterly/monthly are accepted; other words are not

    def test_bond_cashflows_and_par(self):
        t, cf, acc = self.k.bond_cashflows(100, 0.06, 2.0, 2)
        np.testing.assert_allclose(t, [0.5, 1.0, 1.5, 2.0])
        np.testing.assert_allclose(cf, [3, 3, 3, 103])
        self.assertEqual(acc, 0.0)
        t, cf, acc = self.k.bond_cashflows(100, 0.06, 1.8, 2)
        np.testing.assert_allclose(t, [0.3, 0.8, 1.3, 1.8])
        self.assertAlmostEqual(acc, 3 * 0.4, places=12)
        t, cf, _ = self.k.bond_cashflows(100, 0.05, 7.0, 2)
        self.assertAlmostEqual(self.k.price_from_yield(t, cf, 0.05, 2), 100.0, places=10)  # par at its own coupon
        price = self.k.price_from_yield(t, cf, 0.0613, 2)
        self.assertAlmostEqual(self.k.yield_from_price(t, cf, price, 2), 0.0613, places=12)

    def test_bond_risk_matches_finite_differences(self):
        t, cf, _ = self.k.bond_cashflows(100, 0.04, 10.0, 2)
        for c in ("continuous", "simple", 1, 2):
            y, h = 0.05, 1e-5
            r = self.k.bond_risk(t, cf, y, c)
            up, dn = self.k.price_from_yield(t, cf, y + h, c), self.k.price_from_yield(t, cf, y - h, c)
            self.assertAlmostEqual(r["modified"], -(up - dn) / (2 * h) / r["price"], places=6)
            self.assertAlmostEqual(r["convexity"], (up - 2 * r["price"] + dn) / h**2 / r["price"], delta=1e-3 * r["convexity"])
            self.assertAlmostEqual(r["dv01"], r["modified"] * r["price"] * 1e-4, places=12)
        r = self.k.bond_risk(t, cf, 0.05, 2)
        self.assertAlmostEqual(r["modified"], r["macaulay"] / 1.025, places=12)
        zero = self.k.bond_risk([3.0], [100.0], 0.05, 1)
        self.assertAlmostEqual(zero["macaulay"], 3.0, places=14)

    def test_bootstrap_reprices_par_bonds(self):
        par = np.array([0.03, 0.032, 0.035, 0.036, 0.038, 0.04])
        times, dfs = self.k.bootstrap_par_curve([0.5, 1, 1.5, 2, 2.5, 3], par, 2)
        for n in range(len(par)):
            self.assertAlmostEqual(par[n] / 2 * dfs[: n + 1].sum() + dfs[n], 1.0, places=14)
        _, flat = self.k.bootstrap_par_curve([1, 2, 3], [0.05] * 3, 1)
        np.testing.assert_allclose(flat, 1.05 ** -np.arange(1, 4), rtol=1e-14)
        with self.assertRaises(ValueError):
            self.k.bootstrap_par_curve([1, 2, 5], [0.03, 0.035, 0.04], 1)  # gaps must be filled first

    def test_act_365_is_days_over_365(self) -> None:  # 4_6
        self.assertAlmostEqual(self.k.year_fraction("2024-01-01", "2024-07-01", "ACT/365"), 182 / 365)
        self.assertAlmostEqual(self.k.year_fraction("2024-01-01", "2024-07-01", "act/365"), 182 / 365)
        with self.assertRaises(ValueError):
            self.k.year_fraction("2024-01-01", "2024-07-01", "ACT/ACT")

    def test_bootstrap_with_gaps_reprices_every_par_bond(self) -> None:  # 4_5
        mats, pars = [1, 2, 3, 5, 7, 10], [0.045, 0.0475, 0.049, 0.052, 0.054, 0.0565]
        for interp in ("linear_zero", "log_linear_df"):
            t, z, dfs = self.k.bootstrap_par_curve_gaps(mats, pars, 1, "continuous", interp)
            self.assertEqual(list(t), mats)
            np.testing.assert_allclose(dfs, np.exp(-z * np.array(mats)), rtol=1e-12)
            for T, c in zip(mats, pars):  # each par bond prices at par on the curve it built
                dates = np.arange(1, T + 1)
                if interp == "linear_zero":
                    zs = np.interp(dates, mats, z, left=z[0])
                    pv = c * np.exp(-zs * dates).sum() + np.exp(-z[mats.index(T)] * T)
                    self.assertAlmostEqual(pv, 1.0, places=12)
        # on a full grid nothing is interpolated: the same discount factors as bootstrap_par_curve
        _, _, gap_dfs = self.k.bootstrap_par_curve_gaps([1, 2, 3], [0.03, 0.035, 0.04], 1)
        _, grid_dfs = self.k.bootstrap_par_curve([1, 2, 3], [0.03, 0.035, 0.04], 1)
        np.testing.assert_allclose(gap_dfs, grid_dfs, rtol=1e-12)
        with self.assertRaises(ValueError):
            self.k.bootstrap_par_curve_gaps([1, 2.3], [0.03, 0.04], 1)  # off the coupon grid

    def test_nelson_siegel_svensson_and_key_rates(self):
        self.assertAlmostEqual(self.k.nelson_siegel(0.0, 0.04, -0.02, 0.01, 2.0), 0.02, places=15)
        self.assertAlmostEqual(self.k.nelson_siegel(1e4, 0.04, -0.02, 0.01, 2.0), 0.04 + (-0.02 + 0.01) * 2.0 / 1e4, places=15)
        t = np.array([0.25, 1, 5, 30])
        np.testing.assert_allclose(self.k.svensson(t, 0.04, -0.02, 0.01, 0.0, 2.0, 5.0),
                                   self.k.nelson_siegel(t, 0.04, -0.02, 0.01, 2.0), rtol=0, atol=1e-16)
        times = np.linspace(0, 40, 401)
        keys = [1, 2, 5, 10, 30]
        total = sum(self.k.key_rate_bump(times, keys, i, 1e-4) for i in range(len(keys)))
        np.testing.assert_allclose(total, 1e-4, rtol=0, atol=1e-18)
        b = self.k.key_rate_bump([2, 3.5, 5, 7.5, 10], keys, 2, 1.0)
        np.testing.assert_allclose(b, [0, 0.5, 1, 0.5, 0])


@unittest.skipUnless(HAVE_STACK, "needs the agent image")
class TestRegression(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from helpers import regression
        cls.k = regression
        rng = np.random.default_rng(11)
        n = 300
        x = rng.standard_normal((n, 2))
        e = np.zeros(n)
        for t in range(1, n):  # autocorrelated, heteroskedastic errors
            e[t] = 0.6 * e[t - 1] + rng.standard_normal() * (1 + abs(x[t, 0]))
        cls.X, cls.y = x, 0.5 + x @ np.array([1.0, -0.3]) + e

    def test_ols_standard_errors_match_statsmodels(self):
        import statsmodels.api as sm
        Xc = sm.add_constant(self.X)
        cases = [("classical", {}, dict(cov_type="nonrobust")), ("hc0", {}, dict(cov_type="HC0")),
                 ("hc1", {}, dict(cov_type="HC1"))]
        for lags in (1, 5):
            for small in (False, True):
                cases.append(("newey_west", dict(lags=lags, small_sample=small),
                              dict(cov_type="HAC", cov_kwds={"maxlags": lags, "use_correction": small})))
        for cov, mine_kw, sm_kw in cases:
            mine = self.k.ols(self.y, self.X, True, cov, **mine_kw)
            theirs = sm.OLS(self.y, Xc).fit(**sm_kw)
            np.testing.assert_allclose(mine["params"], theirs.params, rtol=1e-12)
            np.testing.assert_allclose(mine["se"], theirs.bse, rtol=1e-10, err_msg=f"{cov} {mine_kw}")
        fit = self.k.ols(self.y, self.X, True, "classical")
        theirs = sm.OLS(self.y, Xc).fit()
        self.assertAlmostEqual(fit["r2"], theirs.rsquared, places=12)
        self.assertAlmostEqual(fit["adj_r2"], theirs.rsquared_adj, places=12)
        np.testing.assert_allclose(fit["p_t"], theirs.pvalues, rtol=1e-8)
        with self.assertRaises(ValueError):
            self.k.ols(self.y, self.X, True, "newey_west", lags=3)  # the small-sample switch is never assumed

    def test_newey_west_mean_is_the_intercept_only_regression(self):
        x = self.y[:200]
        for small in (False, True):
            m, se, t = self.k.newey_west_mean(x, 4, small)
            fit = self.k.ols(x, np.ones((len(x), 1)), False, "newey_west", lags=4, small_sample=small)
            self.assertAlmostEqual(m, fit["params"][0], places=12)
            self.assertAlmostEqual(se, fit["se"][0], places=12)
        _, se0, _ = self.k.newey_west_mean(x, 0, False)
        self.assertAlmostEqual(se0, np.std(x, ddof=0) / math.sqrt(len(x)), places=13)

    def test_fama_macbeth(self):
        rng = np.random.default_rng(5)
        rows = []
        for month in range(24):
            beta = rng.standard_normal(40)
            ret = 0.01 + 0.02 * beta + rng.standard_normal(40) * 0.05
            n_keep = 40 if month != 3 else 2  # one thin month to be skipped
            rows += [{"month": month, "ret": r, "beta": b} for r, b in zip(ret[:n_keep], beta[:n_keep])]
        frame = pd.DataFrame(rows)
        out = self.k.fama_macbeth(frame, "ret", ["beta"], "month", True, min_obs=10, se="classic")
        self.assertEqual(out["skipped"], [3])
        slopes = []
        for month, g in frame.groupby("month"):
            if month == 3:
                continue
            slopes.append(np.polyfit(g["beta"], g["ret"], 1)[0])
        self.assertAlmostEqual(out["mean"]["beta"], np.mean(slopes), places=12)
        self.assertAlmostEqual(out["se"]["beta"], np.std(slopes, ddof=1) / math.sqrt(len(slopes)), places=12)
        nw = self.k.fama_macbeth(frame, "ret", ["beta"], "month", True, 10, "newey_west", lags=2, small_sample=False)
        self.assertAlmostEqual(nw["se"]["beta"], self.k.newey_west_mean(slopes, 2, False)[1], places=12)


@unittest.skipUnless(HAVE_STACK, "needs the agent image")
class TestGarch(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from helpers import garch
        cls.k = garch
        rng = np.random.default_rng(21)
        n, omega, alpha, beta = 4000, 2e-6, 0.08, 0.9
        s2, r = omega / (1 - alpha - beta), np.empty(n)
        for t in range(n):
            r[t] = math.sqrt(s2) * rng.standard_normal()
            s2 = omega + alpha * r[t] ** 2 + beta * s2
        cls.r = r

    def test_variance_recursion(self):
        r = self.r[:50]
        out = self.k.garch11_variance(r, 1e-6, 0.1, 0.85, "sample_ddof1")
        s2 = [np.var(r, ddof=1)]
        for x in r:
            s2.append(1e-6 + 0.1 * x * x + 0.85 * s2[-1])
        np.testing.assert_allclose(out, s2, rtol=1e-13)
        self.assertAlmostEqual(self.k.garch11_variance(r, 1e-6, 0.1, 0.85, "unconditional")[0], 1e-6 / 0.05, places=15)
        with self.assertRaises(ValueError):
            self.k.garch11_variance(r, 1e-6, 0.1, 0.85, "backcast")

    def test_loglik_matches_arch_at_fixed_parameters(self):
        from arch import arch_model
        r, bc = self.r[:1500], 3e-5
        for dist, params, extra in (("normal", [2e-6, 0.08, 0.9], {}), ("t", [2e-6, 0.08, 0.9, 6.0], {"nu": 6.0})):
            am = arch_model(r, mean="Zero", vol="GARCH", p=1, q=1, dist="studentst" if dist == "t" else "normal", rescale=False)
            omega, alpha, beta = params[:3]
            sigma2 = np.empty(len(r))  # arch's own recursion and density, with our backcast
            am.volatility.compute_variance(np.array(params[:3]), r, sigma2, bc, am.volatility.variance_bounds(r))
            theirs = am.distribution.loglikelihood(np.array(params[3:]), r, sigma2, individual=False)
            mine_s2 = self.k.garch11_variance(r, omega, alpha, beta, omega + (alpha + beta) * bc)
            np.testing.assert_allclose(mine_s2[1:-1], sigma2[1:], rtol=1e-12)  # arch: sigma2_0 = omega + (alpha + beta) bc
            mine = self.k.garch11_loglik(r, omega, alpha, beta, omega + (alpha + beta) * bc, dist=dist, **extra)
            self.assertAlmostEqual(mine, float(theirs), places=7, msg=dist)

    def test_fit_recovers_the_parameters_and_maximizes(self):
        from arch import arch_model
        fit = self.k.garch11_fit(self.r, "zero", "sample_ddof1")
        self.assertTrue(fit["success"])
        self.assertAlmostEqual(fit["alpha"], 0.08, delta=0.03)
        self.assertAlmostEqual(fit["beta"], 0.9, delta=0.04)
        self.assertAlmostEqual(fit["loglik"], self.k.garch11_loglik(self.r, fit["omega"], fit["alpha"], fit["beta"], "sample_ddof1"), places=6)
        p = arch_model(self.r, mean="Zero", rescale=False).fit(disp="off").params
        at_arch = self.k.garch11_loglik(self.r, p["omega"], p["alpha[1]"], p["beta[1]"], "sample_ddof1")
        self.assertGreaterEqual(fit["loglik"], at_arch - 1e-6)
        const = self.k.garch11_fit(self.r + 0.001, "constant", "sample_ddof1")
        self.assertAlmostEqual(const["mu"], 0.001 + float(np.mean(self.r)), delta=3e-4)

    def test_forecast(self):
        f = self.k.garch11_forecast(4e-4, 2e-6, 0.08, 0.9, 500)
        self.assertAlmostEqual(f[0], 4e-4, places=17)
        V = 2e-6 / (1 - 0.98)
        self.assertAlmostEqual(f[-1], V + 0.98**499 * (4e-4 - V), places=17)
        self.assertAlmostEqual(f[1], 2e-6 + 0.98 * 4e-4, places=17)  # two steps: omega + (alpha + beta) sigma2_next


@unittest.skipUnless(HAVE_STACK, "needs the agent image")
class TestProcesses(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from helpers import processes
        cls.k = processes

    def test_ou_fit_inverts_the_exact_simulation(self):
        rng = np.random.default_rng(3)
        kappa, theta, sigma, dt = 5.0, 0.03, 0.02, 1 / 252
        x = self.k.ou_paths_exact(0.05, kappa, theta, sigma, dt, rng.standard_normal(100000))
        fit = self.k.ou_fit(x, dt, "exact", 2)
        self.assertAlmostEqual(fit["kappa"], kappa, delta=0.6)
        self.assertAlmostEqual(fit["theta"], theta, delta=0.002)
        self.assertAlmostEqual(fit["sigma"], sigma, delta=0.0005)
        b, a = np.polyfit(x[:-1], x[1:], 1)
        self.assertAlmostEqual(fit["b"], b, places=12)
        e = fit["b"]
        euler = self.k.ou_fit(x, dt, "euler", 2)
        self.assertAlmostEqual(euler["kappa"], (1 - e) / dt, places=9)
        explosive = [1.0]
        for _ in range(300):
            explosive.append(1.02 * explosive[-1] + 0.01 * rng.standard_normal())
        out = self.k.ou_fit(explosive, dt, "exact", 2)
        self.assertFalse(out["mean_reverting"])
        self.assertTrue(math.isnan(out["kappa"]))

    def test_gbm_paths(self):
        z = np.random.default_rng(1).standard_normal((5, 3))
        paths = self.k.gbm_paths(100.0, 0.03, 0.2, 0.1, z)
        manual = 100 * np.exp(np.cumsum((0.03 - 0.02) * 0.1 + 0.2 * math.sqrt(0.1) * z, axis=0))
        np.testing.assert_allclose(paths[1:], manual, rtol=1e-14)
        np.testing.assert_array_equal(paths[0], 100.0)

    def test_first_passage_identities(self):
        a, T, s = 0.3, 2.0, 0.4
        from scipy.stats import norm
        self.assertAlmostEqual(self.k.first_passage_cdf(a, T, 0.0, s), 2 * norm.sf(a / (s * math.sqrt(T))), places=14)
        self.assertAlmostEqual(self.k.first_passage_cdf(a, 1e6, -0.1, s), math.exp(2 * -0.1 * a / s**2), places=6)
        for mu in (-0.2, 0.0, 0.15):
            for level in (0.3, -0.25):
                h = 1e-5
                dcdf = (self.k.first_passage_cdf(level, T + h, mu, s) - self.k.first_passage_cdf(level, T - h, mu, s)) / (2 * h)
                self.assertAlmostEqual(dcdf, self.k.first_passage_pdf(level, T, mu, s), places=6)
            # the minimum of X is minus the maximum of -X
            self.assertAlmostEqual(self.k.bm_min_cdf(-0.2, T, mu, s, 0.1),
                                   1 - self.k.bm_max_cdf(0.2, T, -mu, s, -0.1), places=14)
        self.assertEqual(self.k.bm_max_cdf(-0.1, T, 0.1, s), 0.0)  # below the start: impossible


@unittest.skipUnless(HAVE_STACK, "needs the agent image")
class TestNewOptions(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from helpers import options
        cls.o = options

    def test_binary_barrier_in_out_parity_and_limits(self):
        S, T, r, sig, q, cash = 100.0, 0.75, 0.04, 0.3, 0.01, 5.0
        for payoff in ("cash", "asset"):
            for option, K in (("call", 105.0), ("put", 95.0), ("none", 100.0)):
                for down, H in ((True, 85.0), (False, 120.0)):
                    pre = "down" if down else "up"
                    i = self.o.binary_barrier(S, K, H, T, r, sig, pre + "_in", payoff, option, q, cash)
                    o = self.o.binary_barrier(S, K, H, T, r, sig, pre + "_out", payoff, option, q, cash)
                    if option == "none":
                        vanilla = cash * math.exp(-r * T) if payoff == "cash" else S * math.exp(-q * T)
                    elif payoff == "cash":
                        vanilla = float(self.o.cash_or_nothing(S, K, T, r, sig, cash, option, q))
                    else:
                        vanilla = float(self.o.asset_or_nothing(S, K, T, r, sig, option, q))
                    self.assertAlmostEqual(i + o, vanilla, places=11, msg=f"{payoff} {option} {pre}")
                    self.assertGreaterEqual(min(i, o), -1e-14)
        far = self.o.binary_barrier(S, 105.0, 1e-6, T, r, sig, "down_out", "cash", "call", q, cash)
        self.assertAlmostEqual(far, float(self.o.cash_or_nothing(S, 105.0, T, r, sig, cash, "call", q)), places=11)
        self.assertEqual(self.o.binary_barrier(80.0, 105.0, 85.0, T, r, sig, "down_out", "cash", "call", q), 0.0)
        # a down-and-out call with K above H equals vanilla minus the down-and-in from barrier() at zero rebate
        di = self.o.barrier(S, 105.0, 85.0, T, r, sig, "down_in", "call", q)
        do_cash = self.o.binary_barrier(S, 105.0, 85.0, T, r, sig, "down_out", "cash", "call", q, 105.0)
        do_asset = self.o.binary_barrier(S, 105.0, 85.0, T, r, sig, "down_out", "asset", "call", q)
        self.assertAlmostEqual(do_asset - do_cash, float(self.o.bs_price(S, 105.0, T, r, sig, "call", q)) - di, places=10)

    def test_one_touch(self):
        S, T, r, sig, q = 100.0, 1.0, 0.05, 0.25, 0.02
        for H in (80.0, 125.0):
            at_hit = self.o.one_touch(S, H, T, r, sig, "at_hit", q, 1.0)
            at_exp = self.o.one_touch(S, H, T, r, sig, "at_expiry", q, 1.0)
            self.assertGreater(at_hit, at_exp)  # paying earlier is worth more with r > 0
            self.assertLess(at_exp, math.exp(-r * T))
        # at-hit one-touch is barrier()'s rebate term: a knock-out call with a huge strike is only its rebate
        rebate_only = self.o.barrier(S, 1e9, 80.0, T, r, sig, "down_out", "call", q, rebate=1.0)
        self.assertAlmostEqual(self.o.one_touch(S, 80.0, T, r, sig, "at_hit", q), rebate_only, places=12)
        self.assertEqual(self.o.one_touch(S, S, T, r, sig, "at_hit", q, 3.0), 3.0)

    def test_simple_chooser_decomposition(self):
        S, K, t, T, r, sig, q = 100.0, 95.0, 0.25, 1.0, 0.05, 0.3, 0.02
        call = float(self.o.bs_price(S, K, T, r, sig, "call", q))
        put = float(self.o.bs_price(S, K * math.exp(-(r - q) * (T - t)), t, r, sig, "put", q)) * math.exp(-q * (T - t))
        self.assertAlmostEqual(self.o.simple_chooser(S, K, t, T, r, sig, q), call + put, places=10)
        straddle = call + float(self.o.bs_price(S, K, T, r, sig, "put", q))
        self.assertAlmostEqual(self.o.simple_chooser(S, K, T, T, r, sig, q), straddle, places=10)

    def test_crr_binomial(self):
        S, K, T, r, sig, q = 100.0, 100.0, 1.0, 0.05, 0.2, 0.01
        bs = float(self.o.bs_price(S, K, T, r, sig, "put", q))
        self.assertAlmostEqual(self.o.crr_binomial(S, K, T, r, sig, 2000, "put", "european", q), bs, delta=0.002)
        am = self.o.crr_binomial(S, K, T, r, sig, 2000, "put", "american", q)
        self.assertGreater(am, bs)
        self.assertAlmostEqual(am, self.o.baw_american(S, K, T, r, sig, "put", q), delta=0.03)  # BAW is an approximation
        self.assertAlmostEqual(self.o.crr_binomial(S, K, T, r, sig, 2000, "call", "american", 0.0),
                               self.o.crr_binomial(S, K, T, r, sig, 2000, "call", "european", 0.0), places=10)

    def test_discrete_barrier_shift_against_daily_monitoring(self):
        S, K, H, T, r, sig, steps, n = 100.0, 100.0, 90.0, 0.5, 0.05, 0.3, 126, 200000
        dt = T / steps
        z = np.random.default_rng(8).standard_normal((steps, n))
        logs = np.cumsum((r - 0.5 * sig**2) * dt + sig * math.sqrt(dt) * z, axis=0)
        paths = S * np.exp(logs)
        alive = paths.min(axis=0) > H
        pay = np.exp(-r * T) * np.maximum(paths[-1] - K, 0) * alive
        mc, se = pay.mean(), pay.std(ddof=1) / math.sqrt(n)
        continuous = self.o.barrier(S, K, H, T, r, sig, "down_out", "call")
        shifted = self.o.barrier(S, K, self.o.discrete_barrier_shift(H, sig, dt, "down"), T, r, sig, "down_out", "call")
        self.assertGreater(mc - continuous, 5 * se)  # continuous monitoring knocks out more often
        self.assertLess(abs(mc - shifted), 4 * se + 0.01)


@unittest.skipUnless(HAVE_STACK, "needs the agent image")
class TestCopula(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from helpers import copula
        cls.k = copula

    CASES = (("clayton", 2.0, None), ("gumbel", 1.7, None), ("frank", 5.0, None), ("frank", -3.0, None),
             ("gaussian", 0.5, None), ("t", 0.5, 4.0))

    def test_tau_round_trip(self):
        for family, param, _ in self.CASES:
            tau = self.k.param_to_kendall_tau(param, family)
            self.assertAlmostEqual(self.k.kendall_tau_to_param(tau, family), param, places=8, msg=family)

    def test_density_is_the_mixed_derivative_of_the_cdf(self):
        cdfs = {
            "clayton": lambda u, v, t: (u ** -t + v ** -t - 1) ** (-1 / t),
            "gumbel": lambda u, v, t: math.exp(-((-math.log(u)) ** t + (-math.log(v)) ** t) ** (1 / t)),
            "frank": lambda u, v, t: -math.log1p(math.expm1(-t * u) * math.expm1(-t * v) / math.expm1(-t)) / t,
        }
        h = 1e-4
        for family, param, _ in self.CASES:
            if family not in cdfs:
                continue
            C = cdfs[family]
            for u, v in ((0.3, 0.6), (0.8, 0.2), (0.55, 0.5)):
                mixed = (C(u + h, v + h, param) - C(u + h, v - h, param) - C(u - h, v + h, param) + C(u - h, v - h, param)) / (4 * h * h)
                self.assertAlmostEqual(math.exp(self.k.copula_logpdf([[u, v]], family, param)[0]), mixed, delta=1e-5 * max(1, mixed), msg=family)

    def test_elliptical_densities(self):
        from scipy import stats
        u = np.array([[0.2, 0.7], [0.9, 0.95], [0.5, 0.5]])
        z = stats.norm.ppf(u)
        R = np.array([[1, 0.5], [0.5, 1]])
        expected = stats.multivariate_normal(cov=R).logpdf(z) - stats.norm.logpdf(z).sum(axis=1)
        np.testing.assert_allclose(self.k.copula_logpdf(u, "gaussian", 0.5), expected, rtol=1e-12)
        x, nu, rho = stats.t.ppf(u, 4), 4.0, 0.5
        q = (x[:, 0] ** 2 - 2 * rho * x[:, 0] * x[:, 1] + x[:, 1] ** 2) / (1 - rho**2)
        joint = (math.lgamma((nu + 2) / 2) - math.lgamma(nu / 2) - math.log(nu * math.pi) - 0.5 * math.log(1 - rho**2)
                 - (nu + 2) / 2 * np.log1p(q / nu))  # bivariate t density written out
        np.testing.assert_allclose(self.k.copula_logpdf(u, "t", 0.5, df=4.0), joint - stats.t.logpdf(x, nu).sum(axis=1), rtol=1e-10)

    def test_samplers_reproduce_kendalls_tau(self):
        from scipy import stats
        for family, param, df in self.CASES:
            u = self.k.copula_sample(20000, family, param, np.random.default_rng(4), df=df)
            self.assertTrue(np.all((u > 0) & (u < 1)))
            self.assertAlmostEqual(u.mean(), 0.5, delta=0.01)
            tau = stats.kendalltau(u[:, 0], u[:, 1])[0]
            self.assertAlmostEqual(tau, self.k.param_to_kendall_tau(param, family), delta=0.015, msg=family)

    def test_tail_dependence_and_pseudo_observations(self):
        self.assertAlmostEqual(self.k.tail_dependence("t", 0.5, df=4)[0], 0.25, delta=0.005)  # Demarta and McNeil table
        self.assertEqual(self.k.tail_dependence("clayton", 2.0), (2 ** -0.5, 0.0))
        p = self.k.pseudo_observations([[3.0, 1.0], [1.0, 1.0], [2.0, 5.0]], "n_plus_1")
        np.testing.assert_allclose(p, [[0.75, 0.375], [0.25, 0.375], [0.5, 0.75]])


@unittest.skipUnless(HAVE_STACK, "needs the agent image")
class TestFx(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from helpers import fx
        cls.k = fx

    def test_forward_points_direction(self):
        F = self.k.fx_forward(1.10, 0.05, 0.03, 0.5, 0.5, "simple")  # USD (dom) rate above EUR (for)
        self.assertAlmostEqual(F, 1.10 * 1.025 / 1.015, places=14)
        self.assertGreater(F, 1.10)  # the higher-rate currency is at a forward discount
        self.assertAlmostEqual(self.k.fx_forward(1.10, 0.05, 0.03, 0.5, 0.5, "continuous"), 1.10 * math.exp(0.01), places=14)

    def test_strike_from_delta_round_trips(self):
        S, T, rd, rf, sig = 1.10, 0.5, 0.05, 0.03, 0.12
        for delta_type in self.k.DELTA_TYPES:
            for option, deltas in (("call", (0.1, 0.25, 0.4)), ("put", (-0.1, -0.25, -0.5))):
                for d in deltas:
                    K = self.k.fx_strike_from_delta(d, S, T, rd, rf, sig, option, delta_type)
                    self.assertAlmostEqual(self.k.fx_delta(S, K, T, rd, rf, sig, option, delta_type), d, places=10,
                                           msg=f"{delta_type} {option} {d}")


@unittest.skipUnless(HAVE_STACK, "needs the agent image")
class TestRiskAndDataAdditions(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from helpers import data, risk
        cls.r, cls.d = risk, data

    def test_es_contributions_add_up(self):
        L = np.random.default_rng(2).standard_t(5, (2000, 4)) * [1, 2, 0.5, 1.5]
        for tail, kw in (("worst_k", {}), ("at_or_above_var", {"method": "linear"}), ("above_var", {"method": "inverted_cdf"})):
            es, contrib = self.r.es_contributions(L, 0.975, tail, **kw)
            self.assertAlmostEqual(contrib.sum(), es, places=10)
            self.assertAlmostEqual(es, self.r.historical_es(L.sum(axis=1), 0.975, "losses", tail, **kw), places=10)

    def test_vasicek(self):
        from scipy import integrate, stats
        pd_, rho = 0.02, 0.15
        mean = integrate.quad(lambda z: self.r.vasicek_conditional_pd(pd_, rho, z) * stats.norm.pdf(z), -np.inf, np.inf)[0]
        self.assertAlmostEqual(mean, pd_, places=10)
        q = self.r.vasicek_quantile_pd(pd_, rho, 0.999)
        self.assertAlmostEqual(q, self.r.vasicek_conditional_pd(pd_, rho, -stats.norm.ppf(0.999)), places=14)

    def test_parse_amount(self):
        m = {"K": 1e3, "M": 1e6, "B": 1e9}
        got = self.d.parse_amount(["$653,201.93 M", "(1,234)", "-5", "2.5b", "12 apples", "", None, 7, "($3.5 K)"], m)
        np.testing.assert_allclose(got[:4], [653201.93e6, -1234.0, -5.0, 2.5e9])
        self.assertTrue(np.isnan(got[4:7]).all())
        np.testing.assert_allclose(got[7:], [7.0, -3500.0])
        self.assertTrue(np.isnan(self.d.parse_amount(["5%"], m)[0]))  # % only with an explicit factor
        self.assertEqual(self.d.parse_amount(["5%"], {"%": 0.01})[0], 0.05)

    def test_largest_remainder(self):
        np.testing.assert_array_equal(self.d.largest_remainder([0.42, 0.33, 0.25], 10), [4, 3, 3])
        np.testing.assert_array_equal(self.d.largest_remainder([1, 1, 1], 2), [1, 1, 0])  # ties: earlier first
        self.assertEqual(int(self.d.largest_remainder(np.random.default_rng(0).random(50), 1000).sum()), 1000)


@unittest.skipUnless(HAVE_STACK, "needs the agent image")
class TestReviewFixes(unittest.TestCase):
    """One test per confirmed finding of the second review, so none can come back."""

    @classmethod
    def setUpClass(cls):
        from helpers import copula, data, fixed_income, fx, options, performance, processes, regression, risk
        cls.cop, cls.data, cls.fi, cls.fx, cls.o = copula, data, fixed_income, fx, options
        cls.perf, cls.proc, cls.reg, cls.risk = performance, processes, regression, risk

    def test_discrete_tail_average_merges_repeated_values(self):
        self.assertEqual(self.risk.discrete_var_es([0, 1, 1], [0.5, 0.3, 0.2], 0.6, "tail_average"), (1.0, 1.0))
        a = self.risk.discrete_var_es([0, 5, 10, 5], [0.9, 0.03, 0.04, 0.03], 0.92, "tail_average")
        b = self.risk.discrete_var_es([0, 5, 10], [0.9, 0.06, 0.04], 0.92, "tail_average")
        self.assertAlmostEqual(a[1], b[1], places=12)
        self.assertAlmostEqual(a[1], 7.5, places=12)

    def test_statsmodels_hac_default_has_no_small_sample_factor(self):
        import statsmodels.api as sm
        rng = np.random.default_rng(0)
        X = rng.standard_normal((40, 2))
        y = X @ [1.0, 2.0] + rng.standard_normal(40)
        default = sm.OLS(y, sm.add_constant(X)).fit(cov_type="HAC", cov_kwds={"maxlags": 3}).bse
        np.testing.assert_allclose(self.reg.ols(y, X, True, "newey_west", lags=3, small_sample=False)["se"], default, rtol=1e-12)

    def test_own_constant_column_gives_centered_r2(self):
        import statsmodels.api as sm
        rng = np.random.default_rng(1)
        X = sm.add_constant(rng.standard_normal((50, 2)))
        y = X @ [0.5, 1.0, -1.0] + rng.standard_normal(50)
        fit = self.reg.ols(y, X, False, "classical")
        theirs = sm.OLS(y, X).fit()
        self.assertAlmostEqual(fit["r2"], theirs.rsquared, places=12)
        self.assertAlmostEqual(fit["adj_r2"], theirs.rsquared_adj, places=12)

    def test_fama_macbeth_skips_unusable_periods(self):
        rows = [{"t": 0, "y": 1.0, "x": 1.0}, {"t": 0, "y": 2.0, "x": 2.0}]  # 2 rows, 2 parameters
        rows += [{"t": 1, "y": float(i), "x": 3.0} for i in range(5)]  # constant regressor: singular
        rng = np.random.default_rng(2)
        for t in (2, 3, 4):
            rows += [{"t": t, "y": float(v), "x": float(u)} for u, v in rng.standard_normal((6, 2))]
        out = self.reg.fama_macbeth(pd.DataFrame(rows), "y", ["x"], "t", True, min_obs=2, se="classic")
        self.assertEqual(out["skipped"], [0, 1])
        self.assertEqual(list(out["coefs"].index), [2, 3, 4])

    def test_ambiguous_day_counts_and_negative_key_rate_index(self):
        for name in ("ACT/ACT", "30/360"):  # 4_6: "ACT/365" is days / 365
            with self.assertRaises(ValueError):
                self.fi.year_fraction("2023-11-15", "2024-05-15", name)
        times, keys = np.linspace(0, 40, 9), [1, 2, 5, 10, 30]
        np.testing.assert_array_equal(self.fi.key_rate_bump(times, keys, -1, 1.0), self.fi.key_rate_bump(times, keys, 4, 1.0))
        with self.assertRaises(IndexError):
            self.fi.key_rate_bump(times, keys, 5, 1.0)

    def test_frank_independence_turnover_and_masks(self):
        u = self.cop.copula_sample(1000, "frank", 0.0, np.random.default_rng(3))
        self.assertFalse(np.isnan(u).any())
        self.assertEqual(self.perf.turnover(pd.Series({"A": 0.5, "B": 0.5}), np.array([0.5, 0.5]), False), 0.0)
        self.assertAlmostEqual(self.perf.turnover(pd.Series({"A": 0.7, "B": 0.3}), [0.5, 0.5], True), 0.2, places=14)
        frame = pd.DataFrame({"x": [1, 2, 3]}, index=[10, 11, 12])
        with self.assertRaises(ValueError):
            self.data.drop_rows(frame, pd.Series([True, False, False]))  # index 0..2 is not the frame's
        kept, n = self.data.drop_rows(frame, [True, False, None])
        self.assertEqual((n, kept.index.tolist()), (1, [11, 12]))

    def test_parse_amount_signs(self):
        got = self.data.parse_amount(["$-5", "+5", "5.", "−5", "-$5", "1 234"], {})
        np.testing.assert_array_equal(got[:5], [-5.0, 5.0, 5.0, -5.0, -5.0])
        self.assertTrue(np.isnan(got[5]))

    def test_es_contribution_ties_take_earlier_rows(self):
        _, contrib = self.risk.es_contributions([[1.0], [1.0], [1.0], [0.0]], 0.5, "worst_k")
        self.assertEqual(contrib.tolist(), [1.0])
        L = np.array([[0.5, 0.5], [1.0, 0.0], [0.2, 0.8], [0.0, 0.0]])  # three scenarios tied at a loss of 1
        _, contrib = self.risk.es_contributions(L, 0.5, "worst_k")
        np.testing.assert_allclose(contrib, [0.75, 0.25])  # rows 0 and 1, the earliest of the tie

    def test_barriers_and_one_touch_with_negative_rates(self):
        S, K, H, T, r, sig, q = 1.08, 1.08, 1.05, 1.0, -0.0075, 0.06, -0.005
        do = self.o.barrier(S, K, H, T, r, sig, "down_out", "call", q)
        by_parts = (self.o.binary_barrier(S, K, H, T, r, sig, "down_out", "asset", "call", q)
                    - K * self.o.binary_barrier(S, K, H, T, r, sig, "down_out", "cash", "call", q))
        self.assertAlmostEqual(do, by_parts, places=12)
        self.assertAlmostEqual(do + self.o.barrier(S, K, H, T, r, sig, "down_in", "call", q),
                               float(self.o.bs_price(S, K, T, r, sig, "call", q)), places=12)
        from scipy.integrate import quad
        a, nu = math.log(H / S), (r - q) - sig**2 / 2
        expected = quad(lambda t: math.exp(-r * t) * self.proc.first_passage_pdf(a, t, nu, sig), 0, T, epsabs=1e-13, limit=500)[0]
        self.assertAlmostEqual(self.o.one_touch(S, H, T, r, sig, "at_hit", q), expected, places=9)

    def test_out_rebate_paid_at_expiry(self):
        S, K, H, T, r, sig, q, R = 100.0, 100.0, 90.0, 1.0, 0.05, 0.25, 0.0, 3.0
        for timing, pay in (("at_hit", "at_hit"), ("at_expiry", "at_expiry")):
            extra = (self.o.barrier(S, K, H, T, r, sig, "down_out", "call", q, R, out_rebate=timing)
                     - self.o.barrier(S, K, H, T, r, sig, "down_out", "call", q, 0.0))
            self.assertAlmostEqual(extra, self.o.one_touch(S, H, T, r, sig, pay, q, R), places=12)

    def test_baw_where_haugs_iteration_fails(self):
        for args, crr_tol in (((100, 100, 2.0, 0.005, 0.05, "call", 0.12), 0.03), ((100, 100, 1.0, 0.03, 0.05, "call", 0.2), 0.03),
                              ((100, 100, 1.0, 0.0, 0.2, "call", 0.03), 0.03)):
            S, K, T, r, sig, opt, q = args
            price = self.o.baw_american(S, K, T, r, sig, opt, q)
            self.assertAlmostEqual(price, self.o.crr_binomial(S, K, T, r, sig, 2000, opt, "american", q), delta=crr_tol)
            s_star = self.o.baw_critical_price(K, T, r, sig, opt, q)
            self.assertAlmostEqual(self.o.baw_american(s_star * 1.001, K, T, r, sig, opt, q), s_star * 1.001 - K, places=9)
        self.assertEqual(self.o.baw_american(100, 100, 1, -0.01, 0.2, "put"), float(self.o.bs_price(100, 100, 1, -0.01, 0.2, "put")))
        self.assertEqual(self.o.baw_critical_price(100, 1, -0.01, 0.2, "put"), 0.0)

    def test_geske_inner_put_out_of_reach_and_other_edges(self):
        S, Ko, Ki, T1, T2, r, sig = 100.0, 120.0, 100.0, 0.25, 1.0, 0.05, 0.25
        self.assertEqual(self.o.geske_compound(S, Ko, Ki, T1, T2, r, sig, "call_on_put"), 0.0)
        self.assertAlmostEqual(self.o.geske_compound(S, Ko, Ki, T1, T2, r, sig, "put_on_put"),
                               Ko * math.exp(-r * T1) - float(self.o.bs_price(S, Ki, T2, r, sig, "put")), places=12)
        high = float(self.o.bs_price(100, 100, 1, 0.0, 12.0))
        self.assertAlmostEqual(self.o.implied_vol(high, 100, 100, 1, 0.0), 12.0, places=6)
        with self.assertRaises(ValueError):
            self.o.lookback_floating(100, 110, 0.5, 0.05, 0.2, "call")  # a running minimum above spot
        with self.assertRaises(ValueError):
            self.fx.fx_strike_from_delta(0.25, 1.1, 0.5, 0.05, 0.03, 0.1, "Call", "spot")

    def test_processes_edges(self):
        self.assertEqual(self.proc.bm_max_cdf(10, 1, 1, 0.1), 1.0)
        self.assertAlmostEqual(self.proc.first_passage_cdf(0.5, 1.0, 0.3, 0.02), 0.0, places=12)
        z = np.random.default_rng(4).standard_normal(50)
        np.testing.assert_allclose(self.proc.ou_paths_exact(1.0, 0.0, 0.0, 0.2, 0.01, z)[1:],
                                   1.0 + np.cumsum(0.2 * math.sqrt(0.01) * z), rtol=1e-13)
        with self.assertRaises(ValueError):
            self.proc.ou_fit(np.arange(10.0), 1.0, "Exact", 2)


@unittest.skipUnless(HAVE_STACK, "needs the agent image")
class TestHelperLevels(unittest.TestCase):
    def test_cards_index_and_usage_lines(self):
        import importlib
        import helpers
        self.assertEqual(len(helpers.cards().splitlines()), len(helpers.GROUPS))
        self.assertEqual(set(helpers.USAGE), set(helpers.GROUPS))
        for group in helpers.GROUPS:
            text = helpers.index(group)
            self.assertTrue(text.startswith(f"helpers.{group}:"))
            self.assertIn(f"  e.g. {helpers.USAGE[group]}", text)
            module = importlib.import_module(f"helpers.{group}")
            scope = {"np": np, "pd": pd, **{k: getattr(module, k) for k in dir(module) if not k.startswith("_")}}
            exec(helpers.USAGE[group], scope)  # every usage line runs as written
        with self.assertRaises(ValueError):
            helpers.index("risks")
        self.assertEqual(helpers.index().count("  e.g. "), len(helpers.GROUPS))


if __name__ == "__main__":
    unittest.main()
