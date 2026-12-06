"""Tests for the 4_12 additions to helpers.processes (ou_fit options, ou_moments, correlated_normals) and helpers.garch
(the arch-style backcast start), each against an independent check: a hand computation, a second implementation, an
ODE solution, a simulation with a tolerance, or the arch package itself."""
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


@unittest.skipUnless(HAVE_STACK, "needs the agent image")
class TestOuFitOptions(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from helpers import processes
        cls.k = processes
        cls.dt = 1 / 252
        cls.x = processes.ou_paths_exact(0.05, 5.0, 0.03, 0.02, cls.dt, np.random.default_rng(7).standard_normal(3000))

    def test_defaults_unchanged_and_resid_ddof_divisor(self):
        x, dt = self.x, self.dt
        b, a = np.polyfit(x[:-1], x[1:], 1)
        e = x[1:] - (a + b * x[:-1])
        n = len(e)
        for ddof in (0, 1, 2, 3, -1):
            fit = self.k.ou_fit(x, dt, "exact", ddof)
            sd = math.sqrt(float(e @ e) / (n - ddof))  # divisor n - resid_ddof, by hand
            self.assertAlmostEqual(fit["resid_sd"], sd, places=13)
            kappa = -math.log(b) / dt
            self.assertAlmostEqual(fit["kappa"], kappa, places=8)
            self.assertAlmostEqual(fit["sigma"], sd * math.sqrt(2 * kappa / (1 - b * b)), places=12)
            self.assertAlmostEqual(fit["theta"], a / (1 - b), places=10)
        self.assertEqual(fit["n_pairs"], n)
        self.assertNotIn("residuals", self.k.ou_fit(x, dt, "exact", 2))
        with self.assertRaises(ValueError):
            self.k.ou_fit(x[:3], dt, "exact", 2)  # 2 pairs, ddof 2

    def test_return_residuals(self):
        fit = self.k.ou_fit(self.x, self.dt, "euler", 2, return_residuals=True)
        e = self.x[1:] - (fit["a"] + fit["b"] * self.x[:-1])
        np.testing.assert_allclose(fit["residuals"], e, atol=1e-15)
        self.assertAlmostEqual(fit["resid_sd"], math.sqrt(float(e @ e) / (len(e) - 2)), places=14)

    def test_pair_mask_matches_regression_on_stacked_segments(self):
        rng = np.random.default_rng(11)
        s1 = self.k.ou_paths_exact(0.0, 3.0, 1.0, 0.3, 0.01, rng.standard_normal(400))
        s2 = self.k.ou_paths_exact(5.0, 3.0, 1.0, 0.3, 0.01, rng.standard_normal(500))  # a jump at the join
        x = np.concatenate([s1, s2])
        mask = np.ones(len(x) - 1, bool)
        mask[len(s1) - 1] = False  # the pair (last of s1, first of s2)
        fit = self.k.ou_fit(x, 0.01, "exact", 2, pair_mask=mask, return_residuals=True)
        x0 = np.concatenate([s1[:-1], s2[:-1]])
        x1 = np.concatenate([s1[1:], s2[1:]])
        b, a = np.polyfit(x0, x1, 1)  # second implementation on the explicitly stacked pairs
        self.assertAlmostEqual(fit["b"], b, places=12)
        self.assertAlmostEqual(fit["a"], a, places=12)
        self.assertEqual(fit["n_pairs"], len(x0))
        self.assertEqual(len(fit["residuals"]), len(x0))
        with self.assertRaises(ValueError):
            self.k.ou_fit(x, 0.01, "exact", 2, pair_mask=mask[:-1])
        with self.assertRaises(ValueError):
            self.k.ou_fit(x, 0.01, "exact", 2, pair_mask=mask.astype(int))

    def test_nan_outside(self):
        rng = np.random.default_rng(5)
        dt = 0.01
        ex = [1.0]
        for _ in range(400):
            ex.append(0.1 + 1.01 * ex[-1] + 0.05 * rng.standard_normal())
        default = self.k.ou_fit(ex, dt, "exact", 2)
        self.assertTrue(math.isnan(default["kappa"]) and math.isnan(default["sigma"]))
        out = self.k.ou_fit(ex, dt, "exact", 2, nan_outside=False)
        b, a = np.polyfit(ex[:-1], ex[1:], 1)
        self.assertGreater(b, 1)
        self.assertFalse(out["mean_reverting"])
        self.assertAlmostEqual(out["kappa"], -math.log(b) / dt, places=8)
        self.assertLess(out["kappa"], 0)
        self.assertAlmostEqual(out["theta"], a / (1 - b), places=6)
        self.assertAlmostEqual(out["sigma"], out["resid_sd"] * math.sqrt(2 * out["kappa"] / (1 - b * b)), places=12)
        self.assertTrue(math.isnan(out["half_life"]))
        eu = self.k.ou_fit(ex, dt, "euler", 2, nan_outside=False)
        self.assertAlmostEqual(eu["kappa"], (1 - b) / dt, places=8)
        self.assertAlmostEqual(eu["sigma"], eu["resid_sd"] / math.sqrt(dt), places=14)
        alt = np.array([(-1.0) ** i + 0.01 * rng.standard_normal() for i in range(200)])  # b near -1
        neg = self.k.ou_fit(alt, dt, "exact", 2, nan_outside=False)
        self.assertLess(neg["b"], 0)
        self.assertTrue(math.isnan(neg["kappa"]) and math.isnan(neg["sigma"]))
        self.assertFalse(math.isnan(neg["theta"]))


@unittest.skipUnless(HAVE_STACK, "needs the agent image")
class TestOuMoments(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from helpers import processes
        cls.k = processes

    def test_against_moment_odes(self):
        from scipy.integrate import solve_ivp
        x0, kappa, theta, sigma, lam, mu_j, sj, tau = 0.5, 2.0, 1.0, 0.3, 4.0, -0.1, 0.2, 0.7

        def rhs(_, y):  # d mean = kappa (theta - mean) + lam mu_j; d var = -2 kappa var + sigma^2 + lam E[J^2]
            return [kappa * (theta - y[0]) + lam * mu_j, -2 * kappa * y[1] + sigma**2 + lam * (mu_j**2 + sj**2)]
        sol = solve_ivp(rhs, (0, tau), [x0, 0.0], rtol=1e-12, atol=1e-14)
        out = self.k.ou_moments(x0, kappa, theta, sigma, tau, lam, mu_j, sj)
        self.assertAlmostEqual(out["mean"], sol.y[0, -1], places=9)
        self.assertAlmostEqual(out["variance"], sol.y[1, -1], places=9)
        self.assertAlmostEqual(out["sd"], math.sqrt(out["variance"]), places=15)
        self.assertAlmostEqual(out["stationary_mean"], theta + lam * mu_j / kappa, places=15)
        self.assertAlmostEqual(out["stationary_variance"], (sigma**2 + lam * (mu_j**2 + sj**2)) / (2 * kappa), places=15)
        far = self.k.ou_moments(x0, kappa, theta, sigma, 50.0, lam, mu_j, sj)
        self.assertAlmostEqual(far["mean"], out["stationary_mean"], places=12)
        self.assertAlmostEqual(far["variance"], out["stationary_variance"], places=12)

    def test_plain_ou_against_simulation_and_vector_tau(self):
        x0, kappa, theta, sigma, dt = 0.05, 5.0, 0.03, 0.02, 0.01
        z = np.random.default_rng(2).standard_normal((50, 200000))
        paths = self.k.ou_paths_exact(x0, kappa, theta, sigma, dt, z)
        taus = np.array([0.1, 0.25, 0.5])
        out = self.k.ou_moments(x0, kappa, theta, sigma, taus)
        idx = np.rint(taus / dt).astype(int)
        np.testing.assert_allclose(out["mean"], paths[idx].mean(axis=1), atol=4 * out["sd"].max() / math.sqrt(2e5))
        np.testing.assert_allclose(out["variance"], paths[idx].var(axis=1), rtol=0.02)

    def test_jump_simulation_and_brownian_limit(self):
        rng = np.random.default_rng(9)
        x0, kappa, theta, sigma, lam, mu_j, sj, T, n, m = 0.0, 1.5, 0.2, 0.1, 3.0, 0.05, 0.1, 1.0, 400, 100000
        dt = T / n
        x = np.full(m, x0)
        for _ in range(n):  # Euler with Poisson jumps: an independent simulator
            k = rng.poisson(lam * dt, m)
            x = x + kappa * (theta - x) * dt + sigma * math.sqrt(dt) * rng.standard_normal(m) \
                + k * mu_j + np.sqrt(k) * sj * rng.standard_normal(m)
        out = self.k.ou_moments(x0, kappa, theta, sigma, T, lam, mu_j, sj)
        self.assertAlmostEqual(out["mean"], x.mean(), delta=0.004)
        self.assertAlmostEqual(out["variance"], x.var(), delta=0.03 * out["variance"])
        bm = self.k.ou_moments(1.0, 0.0, 9.0, 0.2, 2.0, lam=1.0, mu_j=0.1, sigma_j=0.1)
        self.assertAlmostEqual(bm["mean"], 1.2, places=15)
        self.assertAlmostEqual(bm["variance"], (0.04 + 0.02) * 2.0, places=15)
        self.assertTrue(math.isnan(bm["stationary_variance"]))
        with self.assertRaises(ValueError):
            self.k.ou_moments(0.0, 1.0, 0.0, 0.1, 1.0, lam=-1.0)


@unittest.skipUnless(HAVE_STACK, "needs the agent image")
class TestCorrelatedNormals(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from helpers import processes
        cls.k = processes
        cls.corr = np.array([[1.0, 0.6, -0.3], [0.6, 1.0, 0.2], [-0.3, 0.2, 1.0]])

    def test_draw_order_reproducible(self):
        L = np.linalg.cholesky(self.corr)
        out = self.k.correlated_normals(np.random.default_rng(42), 10, self.corr)
        self.assertEqual(out.shape, (10, 3))
        np.testing.assert_allclose(out, np.random.default_rng(42).standard_normal((10, 3)) @ L.T, rtol=1e-15)
        alt = self.k.correlated_normals(np.random.default_rng(42), 10, self.corr, layout="assets_by_paths")
        self.assertEqual(alt.shape, (3, 10))
        np.testing.assert_allclose(alt, L @ np.random.default_rng(42).standard_normal((3, 10)), rtol=1e-15)
        legacy = self.k.correlated_normals(np.random.RandomState(1), 4, self.corr)
        np.testing.assert_allclose(legacy, np.random.RandomState(1).standard_normal((4, 3)) @ L.T, rtol=1e-15)

    def test_sample_correlation_and_errors(self):
        out = self.k.correlated_normals(np.random.default_rng(0), 200000, self.corr)
        np.testing.assert_allclose(np.corrcoef(out.T), self.corr, atol=0.01)
        np.testing.assert_allclose(out.std(axis=0), 1.0, atol=0.01)
        for bad in ([[1.0, 0.5], [0.4, 1.0]], [[2.0, 0.5], [0.5, 1.0]], [[1.0, 1.2], [1.2, 1.0]]):
            with self.assertRaises(ValueError):
                self.k.correlated_normals(np.random.default_rng(0), 5, bad)
        with self.assertRaises(ValueError):
            self.k.correlated_normals(np.random.default_rng(0), 5, self.corr, layout="rows")


@unittest.skipUnless(HAVE_STACK, "needs the agent image")
class TestGarchBackcast(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from helpers import garch
        cls.k = garch
        rng = np.random.default_rng(31)
        n, omega, alpha, beta = 3000, 0.05, 0.08, 0.9  # percent-scale returns, so arch does not rescale
        s2, r = omega / (1 - alpha - beta), np.empty(n)
        for t in range(n):
            r[t] = math.sqrt(s2) * rng.standard_normal()
            s2 = omega + alpha * r[t] ** 2 + beta * s2
        cls.r = r

    def test_backcast_value_matches_arch(self):
        from arch import arch_model
        am = arch_model(self.r, mean="Zero", rescale=False)
        self.assertAlmostEqual(self.k.garch11_backcast(self.r), am.volatility.backcast(self.r), places=13)
        w = 0.94 ** np.arange(75)
        self.assertAlmostEqual(self.k.garch11_backcast(self.r), float(w @ self.r[:75] ** 2 / w.sum()), places=13)
        self.assertAlmostEqual(self.k.garch11_backcast([2.0, 4.0]), (4 + 0.94 * 16) / 1.94, places=14)
        with self.assertRaises(ValueError):
            self.k.garch11_variance(self.r, 0.05, 0.08, 0.9, "backcast")  # needs the parameters: still a number

    def test_fit_matches_arch_and_recursion_is_identical(self):
        from arch import arch_model
        for mean, am_mean in (("zero", "Zero"), ("constant", "Constant")):
            am = arch_model(self.r, mean=am_mean, vol="GARCH", p=1, q=1, rescale=False)
            res = am.fit(disp="off")
            p = res.params
            fit = self.k.garch11_fit(self.r, mean, "backcast")
            self.assertTrue(fit["success"])
            self.assertAlmostEqual(fit["alpha"], p["alpha[1]"], delta=0.005, msg=mean)
            self.assertAlmostEqual(fit["beta"], p["beta[1]"], delta=0.01, msg=mean)
            self.assertAlmostEqual(fit["omega"], p["omega"], delta=0.2 * p["omega"], msg=mean)
            self.assertGreaterEqual(fit["loglik"], res.loglikelihood - 1e-3, msg=mean)  # same objective, maximized
            # the recursion at arch's own parameters reproduces arch's conditional variance exactly
            mu = p["mu"] if mean == "constant" else 0.0
            bc = self.k.garch11_backcast(self.r, float(np.mean(self.r)) if mean == "constant" else 0.0)
            self.assertAlmostEqual(fit["backcast"], bc, places=14)
            start = p["omega"] + (p["alpha[1]"] + p["beta[1]"]) * bc
            mine = self.k.garch11_variance(self.r, p["omega"], p["alpha[1]"], p["beta[1]"], start, mu)
            np.testing.assert_allclose(mine[:-1], np.asarray(res.conditional_volatility) ** 2, rtol=1e-10)
            # and the fitted path is that recursion at the fitted parameters
            again = self.k.garch11_variance(self.r, fit["omega"], fit["alpha"], fit["beta"],
                                            fit["omega"] + (fit["alpha"] + fit["beta"]) * bc, fit["mu"])
            np.testing.assert_allclose(fit["sigma2"], again, rtol=1e-13)
            sigma2 = np.empty(len(self.r))  # arch's compute_variance at our fitted parameters
            resid = self.r - fit["mu"]
            am.volatility.compute_variance(np.array([fit["omega"], fit["alpha"], fit["beta"]]), resid, sigma2, bc,
                                           am.volatility.variance_bounds(resid))
            np.testing.assert_allclose(fit["sigma2"][:-1], sigma2, rtol=1e-12)

    def test_backcast_scales_with_units(self):
        small = self.k.garch11_fit(self.r / 100, "zero", "backcast")
        big = self.k.garch11_fit(self.r, "zero", "backcast")
        self.assertAlmostEqual(small["backcast"] * 1e4, big["backcast"], places=10)
        self.assertAlmostEqual(small["alpha"], big["alpha"], places=4)
        self.assertAlmostEqual(small["omega"] * 1e4, big["omega"], delta=1e-3 * big["omega"])


if __name__ == "__main__":
    unittest.main()
