"""Tests for agent_smol/helpers: identities that must hold exactly, a textbook value, finite-difference Greeks, and
estimators against simulated prices with a known volatility. QuantLib cross-checks are in test_helpers_quantlib.py."""
from __future__ import annotations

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

CASES = [  # S, K, T, r, sigma, q
    (100.0, 100.0, 1.0, 0.05, 0.2, 0.0),
    (42.0, 40.0, 0.5, 0.10, 0.2, 0.0),
    (100.0, 120.0, 0.25, 0.03, 0.35, 0.02),
    (80.0, 70.0, 2.0, 0.01, 0.15, 0.04),
]


@unittest.skipUnless(HAVE_STACK, "needs numpy and scipy (present in the agent image)")
class TestOptions(unittest.TestCase):
    def setUp(self) -> None:
        from helpers import options

        self.o = options

    def test_textbook_value(self) -> None:  # Hull, Options Futures and Other Derivatives, the S=42, K=40 example
        self.assertAlmostEqual(float(self.o.bs_price(42, 40, 0.5, 0.1, 0.2, "call")), 4.76, places=2)
        self.assertAlmostEqual(float(self.o.bs_price(42, 40, 0.5, 0.1, 0.2, "put")), 0.81, places=2)

    def test_put_call_parity(self) -> None:
        for S, K, T, r, sig, q in CASES:
            c, p = self.o.bs_price(S, K, T, r, sig, "call", q), self.o.bs_price(S, K, T, r, sig, "put", q)
            self.assertAlmostEqual(float(c - p), S * math.exp(-q * T) - K * math.exp(-r * T), places=10)

    def test_greeks_match_finite_differences(self) -> None:
        for S, K, T, r, sig, q in CASES:
            for opt in ("call", "put"):
                g = self.o.bs_greeks(S, K, T, r, sig, opt, q)
                p = lambda **kw: float(self.o.bs_price(**{**dict(S=S, K=K, T=T, r=r, sigma=sig, option=opt, q=q), **kw}))  # noqa: E731
                h = 1e-4
                close = lambda a, b: self.assertLessEqual(abs(float(a) - b), 1e-6 * max(1.0, abs(b)), (opt, S, K, T, a, b))  # noqa: E731
                close(g["delta"], (p(S=S + h) - p(S=S - h)) / (2 * h))
                close(g["gamma"], (p(S=S + 1e-2) - 2 * p() + p(S=S - 1e-2)) / 1e-4)
                close(g["vega"], (p(sigma=sig + h) - p(sigma=sig - h)) / (2 * h))
                close(g["theta"], -(p(T=T + h) - p(T=T - h)) / (2 * h))  # theta is time passing: minus d/dT
                close(g["rho"], (p(r=r + h) - p(r=r - h)) / (2 * h))

    def test_units_are_explicit(self) -> None:
        base = self.o.bs_greeks(100, 100, 1, 0.05, 0.2, "call")
        pct = self.o.bs_greeks(100, 100, 1, 0.05, 0.2, "call", vega_unit="per_percent", theta_unit="per_calendar_day",
                               days_per_year=365)
        self.assertAlmostEqual(float(pct["vega"]), float(base["vega"]) / 100, places=12)
        self.assertAlmostEqual(float(pct["theta"]), float(base["theta"]) / 365, places=12)
        with self.assertRaises(ValueError):
            self.o.bs_greeks(100, 100, 1, 0.05, 0.2, "call", theta_unit="per_calendar_day")  # no silent 365
        with self.assertRaises(ValueError):
            self.o.bs_price(100, 100, 1, 0.05, 0.2, "Call")

    def test_vectorized(self) -> None:
        S = np.array([90.0, 100.0, 110.0])
        prices = self.o.bs_price(S, 100.0, 1.0, 0.05, 0.2, "call")
        self.assertEqual(prices.shape, (3,))
        self.assertTrue(np.all(np.diff(prices) > 0))

    def test_implied_vol_round_trip_and_bounds(self) -> None:
        for S, K, T, r, sig, q in CASES:
            for opt in ("call", "put"):
                price = float(self.o.bs_price(S, K, T, r, sig, opt, q))
                self.assertAlmostEqual(self.o.implied_vol(price, S, K, T, r, opt, q), sig, places=8)
        self.assertTrue(math.isnan(self.o.implied_vol(0.0, 100, 100, 1, 0.05, "call")))
        self.assertTrue(math.isnan(self.o.implied_vol(150.0, 100, 100, 1, 0.05, "call")))

    def test_black76_is_black_scholes_on_the_forward(self) -> None:
        F, K, T, r, sig = 105.0, 100.0, 0.75, 0.04, 0.25
        df = math.exp(-r * T)
        self.assertAlmostEqual(float(self.o.black76(F, K, T, sig, df, "call")), float(self.o.bs_price(F, K, T, r, sig, "call", q=r)), places=10)
        self.assertAlmostEqual(float(self.o.black76(F, K, T, sig, df, "put")), float(self.o.bs_price(F, K, T, r, sig, "put", q=r)), places=10)

    def test_digitals(self) -> None:
        S, K, T, r, sig, q = 100.0, 95.0, 0.5, 0.03, 0.3, 0.01
        cash = self.o.cash_or_nothing(S, K, T, r, sig, 10.0, "call", q) + self.o.cash_or_nothing(S, K, T, r, sig, 10.0, "put", q)
        self.assertAlmostEqual(float(cash), 10.0 * math.exp(-r * T), places=10)
        vanilla = self.o.asset_or_nothing(S, K, T, r, sig, "call", q) - self.o.cash_or_nothing(S, K, T, r, sig, K, "call", q)
        self.assertAlmostEqual(float(vanilla), float(self.o.bs_price(S, K, T, r, sig, "call", q)), places=10)

    def test_margrabe_reduces_to_black_scholes_and_kirk_to_margrabe(self) -> None:
        S1, S2, T, s1, r, q1 = 100.0, 95.0, 1.0, 0.25, 0.04, 0.01
        self.assertAlmostEqual(self.o.margrabe(S1, S2, T, s1, 0.0, 0.3, q1, r),
                               float(self.o.bs_price(S1, S2, T, r, s1, "call", q1)), places=10)
        F1, F2, s2, rho = 110.0, 100.0, 0.2, 0.5
        self.assertAlmostEqual(self.o.kirk_spread(F1, F2, 0.0, T, r, s1, s2, rho, "call"),
                               self.o.margrabe(F1, F2, T, s1, s2, rho, r, r), places=10)

    def test_baw(self) -> None:
        S, K, T, r, sig = 100.0, 100.0, 1.0, 0.08, 0.25
        self.assertAlmostEqual(self.o.baw_american(S, K, T, r, sig, "call", 0.0), float(self.o.bs_price(S, K, T, r, sig, "call")), places=12)
        for q in (0.0, 0.04):
            for opt in ("call", "put"):
                american = self.o.baw_american(S, K, T, r, sig, opt, q)
                self.assertGreaterEqual(american + 1e-12, float(self.o.bs_price(S, K, T, r, sig, opt, q)))
        self.assertEqual(self.o.baw_american(40.0, 100.0, 1.0, 0.08, 0.25, "put"), 60.0)  # deep in the money: exercise

    def test_baw_critical_price_is_the_exercise_boundary(self) -> None:
        K, T, r, sig, q = 100.0, 1.0, 0.08, 0.25, 0.04
        for opt, inside, outside in (("call", 1.001, 0.95), ("put", 0.999, 1.05)):
            s_star = self.o.baw_critical_price(K, T, r, sig, opt, q)
            intrinsic = (lambda S: S - K) if opt == "call" else (lambda S: K - S)  # noqa: E731
            self.assertAlmostEqual(self.o.baw_american(s_star * inside, K, T, r, sig, opt, q), intrinsic(s_star * inside), places=12)
            self.assertGreater(self.o.baw_american(s_star * outside, K, T, r, sig, opt, q), intrinsic(s_star * outside))
        self.assertEqual(self.o.baw_critical_price(K, T, r, sig, "call", 0.0), float("inf"))

    def test_expiry_and_zero_vol_limits(self) -> None:
        self.assertEqual(self.o.bs_price(105.0, 100.0, 0.0, 0.05, 0.2, "call"), 5.0)
        self.assertEqual(self.o.bs_price(105.0, 100.0, 0.0, 0.05, 0.2, "put"), 0.0)
        self.assertAlmostEqual(self.o.bs_price(100.0, 100.0, 1.0, 0.05, 0.0, "call", 0.01),
                               100 * math.exp(-0.01) - 100 * math.exp(-0.05), places=12)
        self.assertEqual(self.o.black76(103.0, 100.0, 0.0, 0.2, 0.98, "call"), 0.98 * 3.0)
        vec = self.o.bs_price(np.array([105.0, 95.0]), 100.0, np.array([0.0, 0.5]), 0.05, 0.2, "call")
        self.assertEqual(vec[0], 5.0)
        self.assertAlmostEqual(vec[1], float(self.o.bs_price(95.0, 100.0, 0.5, 0.05, 0.2, "call")), places=14)

    def test_geske_parity_limit_and_boundary(self) -> None:
        S, K_inner, K_outer, T_outer, T_inner, r, sig, q = 100.0, 100.0, 8.0, 0.25, 1.0, 0.05, 0.25, 0.01
        c_under = float(self.o.bs_price(S, K_inner, T_inner, r, sig, "call", q))
        p_under = float(self.o.bs_price(S, K_inner, T_inner, r, sig, "put", q))
        price = {k: self.o.geske_compound(S, K_outer=K_outer, K_inner=K_inner, T_outer=T_outer, T_inner=T_inner, r=r,
                                          sigma=sig, kind=k, q=q)
                 for k in ("call_on_call", "put_on_call", "call_on_put", "put_on_put")}
        self.assertAlmostEqual(price["call_on_call"] - price["put_on_call"], c_under - K_outer * math.exp(-r * T_outer), places=5)
        self.assertAlmostEqual(price["call_on_put"] - price["put_on_put"], p_under - K_outer * math.exp(-r * T_outer), places=5)
        tiny = self.o.geske_compound(S, 1e-6, K_inner, T_outer, T_inner, r, sig, "call_on_call", q)
        self.assertAlmostEqual(tiny, c_under, places=5)  # a free right to the inner option is the inner option
        s_star = self.o.geske_critical_price(K_outer, K_inner, T_outer, T_inner, r, sig, "call_on_call", q)
        self.assertAlmostEqual(float(self.o.bs_price(s_star, K_inner, T_inner - T_outer, r, sig, "call", q)), K_outer, places=9)
        with self.assertRaises(ValueError):
            self.o.geske_compound(S, K_outer, K_inner, T_inner, T_outer, r, sig, "call_on_call", q)  # expiries swapped

    def test_lookbacks_dominate_vanillas(self) -> None:
        S, T, r, sig, q = 100.0, 0.5, 0.05, 0.3, 0.01
        self.assertGreater(self.o.lookback_floating(S, S, T, r, sig, "call", q), float(self.o.bs_price(S, S, T, r, sig, "call", q)))
        self.assertGreater(self.o.lookback_floating(S, S, T, r, sig, "put", q), float(self.o.bs_price(S, S, T, r, sig, "put", q)))
        self.assertGreater(self.o.lookback_fixed(S, 105.0, S, T, r, sig, "call", q), float(self.o.bs_price(S, 105.0, T, r, sig, "call", q)))
        self.assertGreater(self.o.lookback_fixed(S, 95.0, S, T, r, sig, "put", q), float(self.o.bs_price(S, 95.0, T, r, sig, "put", q)))
        with self.assertRaises(ValueError):
            self.o.lookback_floating(S, S, T, 0.03, sig, "call", 0.03)  # b = 0 needs the limit form

    def test_forward_start_at_time_zero_is_vanilla(self) -> None:
        self.assertAlmostEqual(self.o.forward_start(100.0, 1.1, 0.0, 1.0, 0.05, 0.2, "call", 0.01),
                               float(self.o.bs_price(100.0, 110.0, 1.0, 0.05, 0.2, "call", 0.01)), places=10)

    def test_barrier_in_plus_out_is_vanilla_and_limits(self) -> None:
        T, r, sig, q, S = 0.75, 0.04, 0.3, 0.01, 100.0
        for opt in ("call", "put"):
            vanilla_by_k = {K: float(self.o.bs_price(S, K, T, r, sig, opt, q)) for K in (90.0, 110.0)}
            for K, vanilla in vanilla_by_k.items():
                for H, side in ((85.0, "down"), (95.0, "down"), (105.0, "up"), (120.0, "up")):
                    total = self.o.barrier(S, K, H, T, r, sig, f"{side}_in", opt, q) + self.o.barrier(S, K, H, T, r, sig, f"{side}_out", opt, q)
                    self.assertAlmostEqual(total, vanilla, places=9, msg=f"{opt} K={K} H={H}")
            self.assertAlmostEqual(self.o.barrier(S, 100.0, 1e-3, T, r, sig, "down_out", opt, q), float(self.o.bs_price(S, 100.0, T, r, sig, opt, q)), places=8)
            self.assertAlmostEqual(self.o.barrier(S, 100.0, 1e6, T, r, sig, "up_out", opt, q), float(self.o.bs_price(S, 100.0, T, r, sig, opt, q)), places=8)
        self.assertEqual(self.o.barrier(80.0, 100.0, 90.0, T, r, sig, "down_out", "call", q, rebate=2.0), 2.0)  # already out
        self.assertAlmostEqual(self.o.barrier(80.0, 100.0, 90.0, T, r, sig, "down_in", "call", q),
                               float(self.o.bs_price(80.0, 100.0, T, r, sig, "call", q)), places=12)  # already in


def simulate_bars(n_bars=4000, steps=390, sigma_day=0.01, sigma_night=0.0, seed=7):
    """OHLC bars from a driftless log price: an overnight jump, then `steps` intraday increments."""
    rng = np.random.default_rng(seed)
    o, h, l, c = (np.empty(n_bars) for _ in range(4))
    price = 0.0
    for i in range(n_bars):
        price += rng.normal(0.0, sigma_night) if sigma_night else 0.0
        path = price + np.concatenate([[0.0], np.cumsum(rng.normal(0.0, sigma_day / math.sqrt(steps), steps))])
        o[i], h[i], l[i], c[i] = path[0], path.max(), path.min(), path[-1]
        price = path[-1]
    return np.exp(o), np.exp(h), np.exp(l), np.exp(c)


@unittest.skipUnless(HAVE_STACK, "needs numpy and scipy (present in the agent image)")
class TestRealizedVol(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from helpers import realized_vol

        cls.rv = realized_vol
        cls.bars = simulate_bars()
        cls.gap_bars = simulate_bars(sigma_night=0.006, seed=11)

    def test_range_estimators_recover_a_known_volatility(self) -> None:
        o, h, l, c = self.bars
        for name, est in (("parkinson", self.rv.parkinson(h, l)), ("garman_klass", self.rv.garman_klass(o, h, l, c)),
                          ("rogers_satchell", self.rv.rogers_satchell(o, h, l, c)), ("close_to_close", self.rv.close_to_close(c))):
            self.assertAlmostEqual(est / 0.01, 1.0, delta=0.06, msg=name)  # a discrete path slightly understates the range

    def test_yang_zhang_includes_the_overnight_part(self) -> None:
        o, h, l, c = self.gap_bars
        total = math.sqrt(0.01**2 + 0.006**2)
        self.assertAlmostEqual(self.rv.yang_zhang(o, h, l, c) / total, 1.0, delta=0.06)
        self.assertLess(self.rv.garman_klass(o, h, l, c), 0.0105)  # Garman-Klass has no overnight term
        with self.assertRaises(ValueError):
            self.rv.yang_zhang(o[:2], h[:2], l[:2], c[:2])

    def test_realized_bipower_and_noise(self) -> None:
        rng = np.random.default_rng(3)
        r = rng.normal(0.0, 0.01 / math.sqrt(23400), 23400)
        self.assertAlmostEqual(self.rv.realized_variance(r) / 1e-4, 1.0, delta=0.03)
        self.assertAlmostEqual(self.rv.bipower_variation(r) / 1e-4, 1.0, delta=0.05)
        jumped = r.copy()
        jumped[5000] += 0.005
        self.assertAlmostEqual(self.rv.realized_variance(jumped) - self.rv.bipower_variation(jumped), 0.005**2, delta=0.4 * 0.005**2)
        noise = 5e-4
        noisy_prices = np.cumsum(r) + rng.normal(0.0, noise, 23400)
        noisy_returns = np.diff(noisy_prices)
        self.assertAlmostEqual(self.rv.bandi_russell_noise_variance(noisy_returns) / noise**2, 1.0, delta=0.1)
        corrected = self.rv.bias_corrected_rv(noisy_returns, self.rv.bandi_russell_noise_variance(noisy_returns))
        self.assertAlmostEqual(corrected, 0.0, delta=1e-12)  # same frequency: the correction removes the whole RV
        self.assertAlmostEqual(self.rv.bipower_variation(r, scale_n_over_n_minus_1=True) / self.rv.bipower_variation(r), 23400 / 23399, places=12)

    def test_inputs_are_checked(self) -> None:
        with self.assertRaises(ValueError):
            self.rv.parkinson([1.0, float("nan")], [0.9, 0.9])
        self.assertAlmostEqual(self.rv.annualize(0.01, 252), 0.01 * math.sqrt(252), places=15)


@unittest.skipUnless(HAVE_STACK, "needs numpy and scipy (present in the agent image)")
class TestRisk(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from helpers import risk

        cls.k = risk
        cls.r = np.round(np.arange(-0.05, 0.15, 0.01), 10)  # 20 returns: -0.05, -0.04, ..., 0.14

    def test_historical_var_by_quantile_method(self) -> None:  # 1 - alpha = 0.05 sits at position 0.95 of 19 gaps
        self.assertAlmostEqual(self.k.historical_var(self.r, 0.95, "linear", "returns"), 0.0405, places=12)
        self.assertAlmostEqual(self.k.historical_var(self.r, 0.95, "lower", "returns"), 0.05, places=12)
        self.assertAlmostEqual(self.k.historical_var(self.r, 0.95, "inverted_cdf", "returns"), 0.05, places=12)
        with self.assertRaises(TypeError):
            self.k.historical_var(self.r, 0.95, "linear")  # which sample the quantile is taken of is never assumed

    def test_historical_var_on_losses_follows_the_task_formula(self) -> None:
        rng = np.random.default_rng(7)
        for n in (250, 1000, 50000):
            losses = rng.standard_t(4, n) * 0.01
            for m in ("lower", "higher", "linear", "nearest", "inverted_cdf"):
                self.assertEqual(self.k.historical_var(losses, 0.99, m, "losses"), float(np.quantile(losses, 0.99, method=m)))
            # 'the value at index ceil(alpha n) - 1 of the sorted losses' and 'smallest x with P(L <= x) >= alpha'
            k = math.ceil(0.95 * n) - 1
            self.assertEqual(self.k.historical_var(losses, 0.95, "inverted_cdf", "losses"), float(np.sort(losses)[k]))
            # the asymmetry this argument exists for: 'lower' on losses is 'higher' on returns
            self.assertEqual(self.k.historical_var(losses, 0.99, "lower", "losses"),
                             self.k.historical_var(-losses, 0.99, "higher", "returns"))

    def test_historical_es_by_tail_definition(self) -> None:
        self.assertAlmostEqual(self.k.historical_es(self.r, 0.95, "returns", "worst_k"), 0.05, places=12)  # k = 1
        self.assertAlmostEqual(self.k.historical_es(self.r, 0.90, "returns", "worst_k"), 0.045, places=12)  # k = 2
        self.assertAlmostEqual(self.k.historical_es(self.r, 0.95, "returns", "at_or_above_var", method="linear"), 0.05, places=12)
        with self.assertRaises(ValueError):
            self.k.historical_es(self.r, 0.95, "returns", "at_or_above_var")
        losses = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 5.0, 6.0, 7.0, 8.0, 10.0])
        self.assertEqual(self.k.historical_es(losses, 0.5, "losses", "at_or_above_var", var=5.0), (5 + 5 + 6 + 7 + 8 + 10) / 6)
        self.assertEqual(self.k.historical_es(losses, 0.5, "losses", "above_var", var=5.0), (6 + 7 + 8 + 10) / 4)
        with self.assertRaises(ValueError):
            self.k.historical_es(losses, 0.5, "losses", "above_var", var=10.0)  # strict tail is empty

    def test_discrete_var_es(self) -> None:
        values, probs = [0.0, 1.0, 2.0, 5.0], [0.90, 0.06, 0.03, 0.01]
        var, es = self.k.discrete_var_es(values, probs, 0.95, "above_var")
        self.assertEqual(var, 1.0)  # P(L <= 0) = 0.90 < 0.95 <= P(L <= 1) = 0.96
        self.assertAlmostEqual(es, (2 * 0.03 + 5 * 0.01) / 0.04, places=14)
        self.assertAlmostEqual(self.k.discrete_var_es(values, probs, 0.95, "at_or_above_var")[1], (0.06 + 0.06 + 0.05) / 0.10, places=14)
        # coherent tail mean: 0.01 of the atom at 1 lies in the 5% tail
        self.assertAlmostEqual(self.k.discrete_var_es(values, probs, 0.95, "tail_average")[1], (0.06 + 0.05 + 1 * 0.01) / 0.05, places=14)
        self.assertEqual(self.k.discrete_var_es(values, probs, 0.96, "above_var")[0], 1.0)  # cumulative 0.96 reaches alpha
        sample = np.repeat(values, [90, 6, 3, 1]).astype(float)  # an equally weighted sample is a discrete distribution
        self.assertEqual(self.k.discrete_var_es(sample, np.full(100, 0.01), 0.95, "above_var")[0],
                         self.k.historical_var(sample, 0.95, "inverted_cdf", "losses"))

    def test_parametric_var_es_match_numerical_integration(self) -> None:
        from scipy import integrate, stats

        mu, sigma, alpha = 0.0005, 0.012, 0.99
        var, es = self.k.normal_var_es(mu, sigma, alpha)
        dist = stats.norm(mu, sigma)
        self.assertAlmostEqual(dist.cdf(-var), 1 - alpha, places=12)
        tail_mean = integrate.quad(lambda x: x * dist.pdf(x), -np.inf, -var)[0] / (1 - alpha)
        self.assertAlmostEqual(es, -tail_mean, places=9)
        loc, scale, df = 0.0003, 0.009, 4.5
        var, es = self.k.student_t_var_es(loc, scale, df, alpha)
        tdist = stats.t(df, loc, scale)
        self.assertAlmostEqual(tdist.cdf(-var), 1 - alpha, places=12)
        tail_mean = integrate.quad(lambda x: x * tdist.pdf(x), -np.inf, -var)[0] / (1 - alpha)
        self.assertAlmostEqual(es, -tail_mean, places=8)

    def test_ewma_recursion_and_start_values(self) -> None:
        r = np.array([0.01, -0.02, 0.015])
        out = self.k.ewma_variance(r, 0.94, init="first_square", timing="ex_ante")
        expected = [1e-4]
        for x in r:
            expected.append(0.94 * expected[-1] + 0.06 * x * x)
        np.testing.assert_allclose(out, expected, rtol=0, atol=1e-18)
        np.testing.assert_array_equal(self.k.ewma_variance(r, 0.94, "first_square", "ex_post"), out[1:])  # includes r_t
        self.assertAlmostEqual(self.k.ewma_variance(r, 0.94, init="sample", timing="ex_ante")[0], float(np.var(r, ddof=1)), places=15)
        self.assertEqual(self.k.ewma_variance(r, 0.94, init=2e-4, timing="ex_ante")[0], 2e-4)
        with self.assertRaises(TypeError):
            self.k.ewma_variance(r, 0.94, "sample")  # the timing is never assumed
        with self.assertRaises(ValueError):
            self.k.ewma_variance(r, 0.94, "smaple", "ex_ante")

    def test_kupiec_matches_the_binomial_likelihood_ratio(self) -> None:
        from scipy import stats

        for n, x, p in ((250, 10, 0.01), (500, 3, 0.01), (1000, 60, 0.05), (250, 0, 0.01)):
            lr, pval = self.k.kupiec_pof(n, x, p)
            expected = 2 * (stats.binom.logpmf(x, n, x / n) - stats.binom.logpmf(x, n, p))
            self.assertAlmostEqual(lr, expected, places=9)
            self.assertAlmostEqual(pval, stats.chi2.sf(expected, 1), places=12)

    def test_christoffersen(self) -> None:
        clustered = np.array([0] * 40 + [1, 1, 1, 1] + [0] * 40 + [1, 1, 1] + [0] * 40)
        out = self.k.christoffersen(clustered, 0.05)
        self.assertEqual(out["counts"], {"n00": 117, "n01": 2, "n10": 2, "n11": 5})  # three runs of 40 zeros: 3 x 39
        self.assertAlmostEqual(out["LR_pof"], self.k.kupiec_pof(len(clustered), 7, 0.05)[0], places=12)
        self.assertAlmostEqual(out["LR_cc"], out["LR_pof"] + out["LR_ind"], places=12)
        self.assertLess(out["p_ind"], 0.001)  # clustered exceedances reject independence
        spread = np.zeros(200, dtype=int)
        spread[::20] = 1
        self.assertGreater(self.k.christoffersen(spread, 0.05)["p_ind"], 0.05)

    def test_gpd_tail_matches_scipy(self) -> None:
        from scipy import integrate, stats

        u, xi, beta, n_total, n_exceed, alpha = 2.0, 0.2, 1.0, 1000, 100, 0.99
        var, es = self.k.gpd_var_es(u, xi, beta, n_total, n_exceed, alpha)
        tail_ratio = n_total / n_exceed * (1 - alpha)
        self.assertAlmostEqual(var, u + stats.genpareto.ppf(1 - tail_ratio, xi, scale=beta), places=10)
        surv = lambda x: stats.genpareto.sf(x - u, xi, scale=beta)  # noqa: E731
        expected_es = var + integrate.quad(surv, var, np.inf)[0] / surv(var)
        self.assertAlmostEqual(es, expected_es, places=7)
        v0, _ = self.k.gpd_var_es(u, 0.0, beta, n_total, n_exceed, alpha)  # exponential tail limit
        self.assertAlmostEqual(v0, u + stats.expon.ppf(1 - tail_ratio, scale=beta), places=10)


@unittest.skipUnless(HAVE_STACK, "needs numpy (present in the agent image)")
class TestPerformance(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from helpers import performance
        cls.k = performance

    def test_drawdown_start_and_sign(self):
        r = [-0.1, 0.2, -0.25, 0.1]  # wealth 0.9, 1.08, 0.81, 0.891
        self.assertAlmostEqual(self.k.max_drawdown(r, "simple", True, "positive"), 0.25)
        self.assertAlmostEqual(self.k.max_drawdown(r, "simple", False, "negative"), -0.25)
        first_loss = [-0.3, 0.1]  # the 30% fall from 1.0 only counts when the path starts at 1.0
        self.assertAlmostEqual(self.k.max_drawdown(first_loss, "simple", True, "positive"), 0.3)
        self.assertEqual(self.k.max_drawdown(first_loss, "simple", False, "positive"), 0.0)
        self.assertEqual(self.k.max_drawdown([0.01, 0.02], "simple", True, "positive"), 0.0)
        logs = np.log1p(np.array(r))
        self.assertAlmostEqual(self.k.max_drawdown(logs, "log", True, "positive"), 0.25)
        self.assertEqual(len(self.k.wealth(r, "simple", True)), 5)

    def test_returns_vol_sharpe(self):
        rng = np.random.default_rng(3)
        r = rng.normal(0.0005, 0.01, 500)
        self.assertAlmostEqual(self.k.annualized_return(r, 252, "arithmetic"), r.mean() * 252)
        self.assertAlmostEqual(self.k.annualized_return(r, 252, "geometric"), np.prod(1 + r) ** (252 / 500) - 1)
        self.assertAlmostEqual(self.k.annualized_return(r, 252, "log_to_simple"), math.exp(r.mean() * 252) - 1)
        self.assertAlmostEqual(self.k.annualized_volatility(r, 252, 1), r.std(ddof=1) * math.sqrt(252))
        self.assertAlmostEqual(self.k.sharpe_ratio(r, 252, 1, "arithmetic", 0.0),
                               r.mean() / r.std(ddof=1) * math.sqrt(252))
        self.assertAlmostEqual(self.k.sharpe_ratio(r, 252, 0, "arithmetic", 0.02),
                               (r.mean() * 252 - 0.02) / (r.std() * math.sqrt(252)))
        with self.assertRaises(ValueError):
            self.k.annualized_return([0.1, float("nan")], 12, "geometric")

    def test_downside_and_sortino(self):
        r = np.array([0.02, -0.01, 0.03, -0.03])
        self.assertAlmostEqual(self.k.downside_deviation(r, 0.0, "all_periods"), math.sqrt((0.01**2 + 0.03**2) / 4))
        self.assertAlmostEqual(self.k.downside_deviation(r, 0.0, "below_target"), math.sqrt((0.01**2 + 0.03**2) / 2))
        expected = r.mean() * 12 / (math.sqrt((0.01**2 + 0.03**2) / 4) * math.sqrt(12))
        self.assertAlmostEqual(self.k.sortino_ratio(r, 12, 0.0, "all_periods", "arithmetic"), expected)

    def test_undefined_ratios_follow_the_task_rule(self) -> None:
        flat = [0.0, 0.0, 0.0]
        with self.assertRaises(ValueError):
            self.k.sharpe_ratio(flat, 252, 1, "arithmetic", 0.0)
        self.assertEqual(self.k.sharpe_ratio(flat, 252, 1, "arithmetic", 0.0, on_zero="zero"), 0.0)
        self.assertTrue(math.isnan(self.k.sharpe_ratio(flat, 252, 1, "arithmetic", 0.0, on_zero="nan")))
        self.assertEqual(self.k.sortino_ratio([0.01, 0.02], 12, 0.0, "all_periods", "arithmetic", on_zero="zero"), 0.0)

    def test_turnover(self):
        import pandas as pd
        new = pd.Series({"A": 0.5, "B": 0.5})
        old = pd.Series({"B": 0.2, "C": 0.8})
        self.assertAlmostEqual(self.k.turnover(new, old, halve=False), 0.5 + 0.3 + 0.8)
        self.assertAlmostEqual(self.k.turnover(new, old, halve=True), 0.8)
        self.assertAlmostEqual(self.k.turnover(new, None, halve=False), 1.0)
        self.assertAlmostEqual(self.k.turnover([0.6, 0.4], [0.5, 0.5], halve=True), 0.1)


@unittest.skipUnless(HAVE_STACK, "needs pandas (present in the agent image)")
class TestData(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from helpers import data
        cls.k = data

    def frame(self):
        import pandas as pd
        return pd.DataFrame({"date": ["2024-01-03", "2024-01-02", "2024-01-03", "2024-01-04"],
                             "a": [0.01, None, 0.02, 0.30], "b": [0.0, 0.01, -0.5, None]})

    def test_read_table(self):
        import pandas as pd
        import tempfile
        tmp = pathlib.Path(tempfile.mkdtemp())
        (tmp / "f.csv").write_text("date,x\n2024-01-01,.\n2024-01-02,1.5\n", encoding="utf-8")
        f = self.k.read_table(tmp / "f.csv", na_values=(".",))
        self.assertTrue(math.isnan(f.x[0]))
        self.assertEqual(f.x[1], 1.5)
        (tmp / "p.json").write_text('{"alpha": 0.99}', encoding="utf-8")
        self.assertEqual(self.k.read_table(tmp / "p.json"), {"alpha": 0.99})
        (tmp / "t.json").write_text('[{"a": 1}, {"a": 2}]', encoding="utf-8")
        self.assertEqual(self.k.read_table(tmp / "t.json").a.tolist(), [1, 2])
        pd.DataFrame({"a": [1, 2]}).to_parquet(tmp / "f.parquet")
        self.assertEqual(self.k.read_table(tmp / "f.parquet").a.tolist(), [1, 2])
        pd.DataFrame({"a": [3]}).to_parquet(tmp / "f.pqt")
        self.assertEqual(self.k.read_table(tmp / "f.pqt").a.tolist(), [3])

    def test_cleaning_steps_count_rows(self):
        f = self.frame()
        out, n = self.k.dedupe(f, ["date"], keep="last")
        self.assertEqual((n, out.a.tolist()[-2]), (1, 0.02))  # file order: the later 2024-01-03 row survives
        out, n = self.k.drop_rows(out, self.k.abs_exceeds(out, ["a", "b"], 0.25))
        self.assertEqual((n, len(out)), (2, 1))  # -0.5 and 0.30 rows; the NaN in a is not an outlier
        out, n = self.k.drop_rows(out, out[["a", "b"]].isna().any(axis=1))
        self.assertEqual((n, len(out)), (1, 0))
        dup = self.frame().assign(b=[1.0, 2.0, 5.0, 4.0])
        out, n = self.k.collapse_duplicates(dup, ["date"], {"b": "median"})
        self.assertEqual((n, out.date.tolist(), out.b.tolist()), (1, ["2024-01-03", "2024-01-02", "2024-01-04"], [3.0, 2.0, 4.0]))

    def test_winsorize_and_audit(self):
        import pandas as pd
        s = pd.Series([1.0, 2.0, 3.0, 4.0, 100.0, None])
        w = self.k.winsorize(s, 0.0, 0.75, "linear")
        self.assertEqual(w.tolist()[:5], [1.0, 2.0, 3.0, 4.0, 4.0])
        self.assertTrue(math.isnan(w.iloc[5]))
        report = self.k.audit(self.frame(), keys=["date"], date_column="date")
        self.assertEqual(report, {"rows": 4, "nan_by_column": {"a": 1, "b": 1}, "duplicate_key_rows": 1,
                                  "unparsed_dates": 0, "dates_strictly_increasing": False})


UNITS = next((p / "units" for p in pathlib.Path(__file__).resolve().parents if (p / "units").is_dir()),
             pathlib.Path("/repo/units"))  # the repo's units/ above this folder, or the repo mounted at /repo
TINY_IXBRL = """<html xmlns="http://www.w3.org/1999/xhtml" xmlns:ix="http://www.xbrl.org/2013/inlineXBRL"
 xmlns:xbrli="http://www.xbrl.org/2003/instance" xmlns:xbrldi="http://xbrl.org/2006/xbrldi"
 xmlns:iso4217="http://www.xbrl.org/2003/iso4217" xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance"><body>
<ix:header><ix:resources>
 <xbrli:context id="FY"><xbrli:entity><xbrli:identifier scheme="http://www.sec.gov/CIK">1</xbrli:identifier></xbrli:entity>
  <xbrli:period><xbrli:startDate>2024-02-01</xbrli:startDate><xbrli:endDate>2025-01-31</xbrli:endDate></xbrli:period></xbrli:context>
 <xbrli:context id="END_SEG"><xbrli:entity><xbrli:identifier scheme="http://www.sec.gov/CIK">1</xbrli:identifier>
  <xbrli:segment><xbrldi:explicitMember dimension="us-gaap:StatementBusinessSegmentsAxis">x:WalmartUSMember</xbrldi:explicitMember></xbrli:segment></xbrli:entity>
  <xbrli:period><xbrli:instant>2025-01-31</xbrli:instant></xbrli:period></xbrli:context>
 <xbrli:unit id="usd"><xbrli:measure>iso4217:USD</xbrli:measure></xbrli:unit>
</ix:resources></ix:header>
<ix:nonNumeric name="dei:DocumentType" contextRef="FY">10-K</ix:nonNumeric>
<ix:nonFraction name="us-gaap:Revenues" contextRef="FY" unitRef="usd" decimals="-6" scale="6" format="ixt:num-dot-decimal">680,985</ix:nonFraction>
<ix:nonFraction name="us-gaap:Loss" contextRef="FY" unitRef="usd" decimals="-6" scale="6" sign="-" format="ixt:num-dot-decimal">2,245</ix:nonFraction>
<ix:nonFraction name="x:Zero" contextRef="FY" unitRef="usd" decimals="INF" format="ixt:fixed-zero">&#8212;</ix:nonFraction>
<ix:nonFraction name="x:Count" contextRef="FY" unitRef="usd" decimals="INF" format="ixt-sec:numwordsen">Three</ix:nonFraction>
<ix:nonFraction name="x:Assets" contextRef="END_SEG" unitRef="usd" decimals="2" format="ixt:num-dot-decimal">1.5</ix:nonFraction>
<ix:nonFraction name="x:Nil" contextRef="FY" unitRef="usd" xsi:nil="true"></ix:nonFraction>
</body></html>"""
TINY_FORM4 = """<?xml version="1.0"?>
<ownershipDocument><documentType>4</documentType><periodOfReport>2025-12-02</periodOfReport>
<issuer><issuerCik>0000000001</issuerCik><issuerName>Acme</issuerName><issuerTradingSymbol>ACME</issuerTradingSymbol></issuer>
<reportingOwner><reportingOwnerId><rptOwnerCik>2</rptOwnerCik><rptOwnerName>Doe Jane</rptOwnerName></reportingOwnerId>
<reportingOwnerRelationship><isDirector>1</isDirector><isOfficer>true</isOfficer><officerTitle>CEO</officerTitle></reportingOwnerRelationship></reportingOwner>
<aff10b5One>0</aff10b5One>
<nonDerivativeTable><nonDerivativeTransaction><securityTitle><value>Common</value></securityTitle>
<transactionDate><value>2025-12-02</value></transactionDate>
<transactionCoding><transactionFormType>4</transactionFormType><transactionCode>S</transactionCode><equitySwapInvolved>0</equitySwapInvolved></transactionCoding>
<transactionAmounts><transactionShares><value>1,000</value></transactionShares>
<transactionPricePerShare><value>12.5</value><footnoteId id="F2"/></transactionPricePerShare>
<transactionAcquiredDisposedCode><value>D</value></transactionAcquiredDisposedCode></transactionAmounts>
<postTransactionAmounts><sharesOwnedFollowingTransaction><value>4000</value></sharesOwnedFollowingTransaction></postTransactionAmounts>
<ownershipNature><directOrIndirectOwnership><value>D</value></directOrIndirectOwnership></ownershipNature><footnoteId id="F1"/>
</nonDerivativeTransaction>
<nonDerivativeHolding><securityTitle><value>Common</value></securityTitle>
<postTransactionAmounts><sharesOwnedFollowingTransaction><value>50</value></sharesOwnedFollowingTransaction></postTransactionAmounts>
<ownershipNature><directOrIndirectOwnership><value>I</value></directOrIndirectOwnership><natureOfOwnership><value>By trust</value></natureOfOwnership></ownershipNature>
</nonDerivativeHolding></nonDerivativeTable>
<footnotes><footnote id="F1">Sold under a
 10b5-1 plan.</footnote><footnote id="F2">Weighted average price.</footnote></footnotes>
</ownershipDocument>"""


@unittest.skipUnless(HAVE_STACK, "needs pandas (present in the agent image)")
class TestSec(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from helpers import sec
        cls.k = sec

    def setUp(self):
        import tempfile
        self.tmp = pathlib.Path(tempfile.mkdtemp())

    def test_13f_rows_longer_than_header_get_official_names(self):
        path = self.tmp / "COVERPAGE.tsv"
        path.write_text("ACCESSION_NUMBER\tISAMENDMENT\tAMENDMENTTYPE\n"
                        "a1\tN\t\t028-1\t\n"
                        "a2\tY\tRESTATEMENT\t028-2\t123\n", encoding="utf-8")
        f = self.k.read_13f_table(path)
        self.assertEqual(list(f.columns), ["ACCESSION_NUMBER", "ISAMENDMENT", "AMENDMENTTYPE", "FORM13FFILENUMBER", "CRDNUMBER"])
        self.assertEqual(f.loc[1, "CRDNUMBER"], "123")
        other = self.tmp / "OTHER.tsv"
        other.write_text("A\tB\n1\t2\t3\n4\t5\n", encoding="utf-8")
        g = self.k.read_13f_table(other)
        self.assertEqual(list(g.columns), ["A", "B", "EXTRA_1"])
        self.assertEqual(g.loc[1, "EXTRA_1"], "")

    def test_13f_conversions(self):
        self.assertEqual(self.k.to_number(["1,234", "", "x", "5"]).tolist()[::3], [1234.0, 5.0])
        self.assertTrue(math.isnan(self.k.to_number([""])[0]))
        d = self.k.parse_sec_date(["31-DEC-2025", "30-sep-2025", ""])
        self.assertEqual([str(x.date()) for x in d[:2]], ["2025-12-31", "2025-09-30"])
        self.assertTrue(d.isna()[2])
        kinds = [self.k.amendment_kind(a, b) for a, b in
                 [("N", ""), ("Y", "RESTATEMENT"), ("y", "New Holdings"), ("Y", ""), ("", "RESTATEMENT")]]
        self.assertEqual(kinds, ["original", "restatement", "new_holdings", "amendment_unspecified", "original"])

    def test_form4(self):
        r = self.k.parse_form4(TINY_FORM4)
        self.assertEqual(r["issuer"], {"cik": "0000000001", "name": "Acme", "symbol": "ACME"})
        self.assertEqual(r["owners"][0]["is_director"], True)
        self.assertEqual(r["owners"][0]["is_officer"], True)
        self.assertIsNone(r["owners"][0]["is_ten_percent_owner"])
        self.assertIs(r["aff10b5One"], False)
        t = r["non_derivative_transactions"][0]
        self.assertEqual((t["code"], t["shares"], t["price"], t["acquired_disposed"], t["shares_owned_after"]),
                         ("S", 1000.0, 12.5, "D", 4000.0))
        self.assertEqual(t["footnotes"], ["F1", "F2"])
        h = r["non_derivative_holdings"][0]
        self.assertEqual((h["shares_owned"], h["direct_indirect"], h["nature_of_ownership"]), (50.0, "I", "By trust"))
        self.assertEqual(r["footnotes"]["F1"], "Sold under a 10b5-1 plan.")
        path = self.tmp / "f.xml"
        path.write_text("<SEC-DOCUMENT>header\n<XML>\n" + TINY_FORM4.split("?>", 1)[1] + "\n</XML>", encoding="utf-8")
        self.assertEqual(self.k.parse_form4(path)["period_of_report"], "2025-12-02")  # wrapped in an EDGAR envelope

    def test_ixbrl(self):
        import zipfile
        facts = {f["name"]: f for f in self.k.ixbrl_facts(TINY_IXBRL)}
        self.assertEqual(facts["us-gaap:Revenues"]["value"], 680985e6)
        self.assertEqual((facts["us-gaap:Revenues"]["period_start"], facts["us-gaap:Revenues"]["period_end"]),
                         ("2024-02-01", "2025-01-31"))
        self.assertEqual(facts["us-gaap:Revenues"]["unit"], "iso4217:USD")
        self.assertEqual(facts["us-gaap:Loss"]["value"], -2245e6)
        self.assertEqual(facts["x:Zero"]["value"], 0.0)
        self.assertEqual(facts["x:Count"]["value"], 3.0)
        self.assertEqual(facts["x:Assets"]["instant"], "2025-01-31")
        self.assertEqual(facts["x:Assets"]["dimensions"], {"us-gaap:StatementBusinessSegmentsAxis": "x:WalmartUSMember"})
        self.assertIsNone(facts["x:Nil"]["value"])
        self.assertEqual((facts["dei:DocumentType"]["kind"], facts["dei:DocumentType"]["value"]), ("text", "10-K"))
        zpath = self.tmp / "filing.zip"
        with zipfile.ZipFile(zpath, "w") as z:
            z.writestr("R1.htm", "<html>no inline facts</html>")
            z.writestr("main.htm", TINY_IXBRL)
        self.assertEqual(len(self.k.ixbrl_facts(zpath)), len(facts))

    def test_public_unit_files(self):
        data13f = UNITS / "t1-13f-amendment-aware-crowding/environment/data"
        form4 = UNITS / "t1-form4-cross-sectional-sale-pressure/environment/data/form4_iot.xml"
        tenk = UNITS / "t1-sec-10k-report-long/environment/data/0000104169-25-000021-xbrl.zip"
        if not (data13f.is_dir() and form4.exists() and tenk.exists()):
            self.skipTest("public unit data not mounted")
        cover = self.k.read_13f_table(data13f / "COVERPAGE.tsv")
        self.assertIn("ADDITIONALINFORMATION", cover.columns)
        info = self.k.read_13f_table(data13f / "INFOTABLE.tsv")
        self.assertFalse(self.k.to_number(info["VALUE"]).isna().any())
        r = self.k.parse_form4(form4)
        self.assertEqual(r["issuer"]["symbol"], "IOT")
        self.assertTrue(all(t["code"] for t in r["non_derivative_transactions"]))
        facts = self.k.ixbrl_facts(tenk)
        numeric = [f for f in facts if f["kind"] == "numeric"]
        self.assertGreater(len(numeric), 1000)
        self.assertEqual(sum(f["value"] is None for f in numeric), 2)  # the two nil CommitmentsAndContingencies
        revenue = [f["value"] for f in numeric if f["name"] == "us-gaap:Revenues" and not f["dimensions"]
                   and f["period_end"] == "2025-01-31"]
        self.assertEqual(revenue[0], 680985e6)  # Walmart FY2025 total revenues, as published


if __name__ == "__main__":
    unittest.main()
