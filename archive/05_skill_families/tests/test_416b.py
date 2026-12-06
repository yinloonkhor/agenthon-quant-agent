"""4_16 coverage fixes: copulas at non-positive tau, the pca card, a calendar-span annualized return."""
import pathlib
import sys
import unittest
import warnings

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import helpers  # noqa: E402
from helpers import copula, performance, regression  # noqa: E402


class TestCoverageFixes(unittest.TestCase):
    def test_archimedean_copulas_fall_back_to_independence(self) -> None:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            self.assertEqual(copula.kendall_tau_to_param(-0.1, "clayton"), 0.0)
            self.assertEqual(copula.kendall_tau_to_param(0.0, "clayton"), 0.0)
            self.assertEqual(copula.kendall_tau_to_param(-0.1, "gumbel"), 1.0)
        self.assertEqual(len(caught), 3)
        self.assertAlmostEqual(copula.kendall_tau_to_param(0.0, "gumbel"), 1.0)
        u = np.array([[0.2, 0.7], [0.5, 0.5]])
        np.testing.assert_allclose(copula.copula_logpdf(u, "clayton", 0.0), 0.0)
        np.testing.assert_allclose(copula.copula_logpdf(u, "gumbel", 1.0), 0.0, atol=1e-12)
        draws = copula.copula_sample(2000, "clayton", 0.0, np.random.default_rng(0))
        self.assertEqual(draws.shape, (2000, 2))
        self.assertEqual(copula.tail_dependence("clayton", 0.0), (0.0, 0.0))
        self.assertAlmostEqual(copula.kendall_tau_to_param(0.5, "clayton"), 2.0)

    def test_pca_card_names_the_sign_rules_and_sklearn_scaling(self) -> None:
        card = [line for line in helpers.index("regression").splitlines() if "pca(" in line][0]
        for word in ("sum_positive", "corr_with_col", "StandardScaler", "ddof=0", "Returns a dict"):
            self.assertIn(word, card)
        try:
            from sklearn.decomposition import PCA
            from sklearn.preprocessing import StandardScaler
        except ImportError:
            self.skipTest("sklearn")
        X = np.random.default_rng(1).standard_normal((40, 3)) @ np.array([[1, 0.5, 0], [0, 1, 0.3], [0, 0, 1]])
        ours = regression.pca(X, standardize=True)["eigenvalues"]
        theirs = PCA().fit(StandardScaler().fit_transform(X)).explained_variance_
        np.testing.assert_allclose(theirs, ours * 40 / 39, rtol=1e-10)

    def test_calendar_span_annualized_return(self) -> None:
        r = np.array([0.01, -0.02, 0.03])
        dates = ["2024-01-01", "2024-02-01", "2024-03-01", "2024-04-01"]
        got = performance.annualized_return(r, 12, "calendar", dates=dates)
        self.assertAlmostEqual(got, np.prod(1 + r) ** (365.25 / 91) - 1, places=12)
        with self.assertRaises(ValueError):
            performance.annualized_return(r, 12, "calendar")
        self.assertAlmostEqual(performance.annualized_return(r, 12, "arithmetic"), 0.08, places=12)


class TestLossSpace(unittest.TestCase):
    def test_var_es_take_loss_parameters_explicitly(self) -> None:
        from helpers import risk
        r = np.random.default_rng(5).normal(0.001, 0.02, 2000)
        from_returns = risk.normal_var_es(r.mean(), r.std(ddof=1), 0.99)
        from_losses = risk.normal_var_es((-r).mean(), (-r).std(ddof=1), 0.99, space="losses")
        np.testing.assert_allclose(from_returns, from_losses, rtol=1e-12)
        t_ret = risk.student_t_var_es(0.001, 0.015, 5, 0.99)
        t_loss = risk.student_t_var_es(-0.001, 0.015, 5, 0.99, space="losses")
        np.testing.assert_allclose(t_ret, t_loss, rtol=1e-12)
        with self.assertRaises(ValueError):
            risk.normal_var_es(0.0, 0.02, 0.99, space="loss")


class TestRetrievalLead(unittest.TestCase):
    def test_lead_band_minimum_score_and_generic_words(self) -> None:
        import retrieve
        skills = {"alpha": "alpha card about swaps\n" + "swap swap leg leg coupon " * 3,
                  "beta": "beta card about equities\n" + "equity equity stock dividend " * 3,
                  "gamma": "gamma card about bonds\n" + "bond bond yield duration " * 3}
        lead_text = "swap coupon leg swap; equity stock"
        top, nxt = retrieve.BM25(skills).ranked(lead_text)[:2]
        self.assertTrue(top[0] < retrieve.SKILL_CLEAR * nxt[0] and top[0] > 0)
        old = retrieve.LEAD_MIN
        try:
            retrieve.LEAD_MIN = 0.0
            loaded, _, named = retrieve.pick("price a swap leg and a coupon; the equity enters once " * 3, skills, {})
            self.assertEqual(loaded, ["alpha"])  # clear win
            loaded, _, named = retrieve.pick(lead_text, skills, {})
            if top[0] >= retrieve.SKILL_LEAD * nxt[0]:
                self.assertEqual((loaded, named), ([top[1]], [nxt[1]]))  # the lead loads, the runner-up is named
            retrieve.LEAD_MIN = 1e9
            loaded, _, named = retrieve.pick("price a swap leg and a coupon", skills, {})
            self.assertEqual(loaded, [])  # a win on a few words only names the skills
        finally:
            retrieve.LEAD_MIN = old
        self.assertEqual(retrieve.BM25(skills).ranked("output csv columns dates")[0][0], 0.0)


class TestRetrievalCases(unittest.TestCase):
    def test_specialists_and_two_close_families(self) -> None:
        import retrieve
        import solve
        import support
        lib = solve.Library()
        cards = dict(lib.cards)
        skills = {n: f"{cards.get(n, '')}\n{support.indexed(b)}" for n, b in lib.bodies.items()}
        cds = ("Bootstrap a CDS hazard-rate curve from par spreads at 1, 3, 5, 7 and 10 years with a 40% recovery, "
               "quarterly premium payments and accrued premium on default; report survival probabilities.")
        self.assertIn("credit-and-loss-models", retrieve.pick(cds, skills, {})[0])
        cap = ("Price a 5-year cap on 3-month SOFR with a flat Black volatility, strip caplet volatilities from cap "
               "quotes at several maturities, and price the corresponding floors through cap-floor parity.")
        self.assertIn("interest-rate-models", retrieve.pick(cap, skills, {})[0])
        both = ("Fit a GARCH(1,1) model to daily returns, price a down-and-out barrier call analytically with its "
                "Greeks using the GARCH volatility forecast, and compute the parametric VaR of a position in the option.")
        loaded = retrieve.pick(both, skills, {})[0]
        self.assertIn("derivatives-pricing", loaded)
        self.assertIn("risk-measurement", loaded)


if __name__ == "__main__":
    unittest.main()
