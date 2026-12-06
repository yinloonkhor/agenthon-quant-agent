"""4_16: object placeholders, a faster gpd_fit, a diagnosis for scripts killed by the system."""
import os
import pathlib
import sys
import tempfile
import time
import unittest

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import support  # noqa: E402
import tools  # noqa: E402
from helpers import fixed_income, risk  # noqa: E402


class TestVersion416(unittest.TestCase):
    def test_an_object_placeholder_means_any_object(self) -> None:
        text = ('## Output: `/app/output/solution.json`\n```json\n{\n  "exclusion_counts": <object>,\n'
                '  "rate": <float>\n}\n```\n')
        with tempfile.TemporaryDirectory() as tmp:
            out = pathlib.Path(tmp)
            (out / "solution.json").write_text('{"exclusion_counts": {"stale": 1}, "rate": 0.5}', encoding="utf-8")
            self.assertEqual(support.output_problems(out, text), [])
            (out / "solution.json").write_text('{"exclusion_counts": 3, "rate": 0.5}', encoding="utf-8")
            problems = support.output_problems(out, text)
            self.assertTrue(any("exclusion_counts" in p and "object" in p for p in problems), problems)

    def test_gpd_fit_is_fast_and_matches_a_full_search(self) -> None:
        from scipy import stats
        rng = np.random.default_rng(3)
        y = stats.genpareto.rvs(0.2, scale=0.01, size=400, random_state=rng)
        began = time.monotonic()
        for _ in range(20):
            fit = risk.gpd_fit(y)
        per_fit = (time.monotonic() - began) / 20
        self.assertLess(per_fit, 0.25)
        c, _, scale = stats.genpareto.fit(y, floc=0)
        self.assertAlmostEqual(fit["xi"], c, places=3)
        self.assertAlmostEqual(fit["beta"], scale, places=5)
        self.assertGreaterEqual(fit["loglik"], float(np.sum(stats.genpareto.logpdf(y, c, 0, scale))) - 1e-9)
        self.assertTrue(np.isfinite(fit["se_xi"]) and fit["se_xi"] > 0)

    def test_a_script_killed_by_the_system_is_explained(self) -> None:
        if os.name != "posix":
            self.skipTest("signals")
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            (root / "task").mkdir()
            fns = tools.make_tools(root / "task", root, 30)
            (root / "k.py").write_text("import os, signal\nos.kill(os.getpid(), signal.SIGKILL)\n", encoding="utf-8")
            with self.assertRaises(tools.ScriptFailed) as caught:
                fns["run_file"]("k.py")
            self.assertIn("killed by the operating system", str(caught.exception))
            self.assertIn("(N, 1)", str(caught.exception))

    def test_implied_vol_accepts_arrays_and_keeps_scalars(self) -> None:
        import pandas as pd
        from helpers import options
        scalar = options.implied_vol(8.0, 100, 100, 0.5, 0.03)
        self.assertIsInstance(scalar, float)
        strikes = np.linspace(80, 120, 50)
        prices = options.bs_price(100, strikes, 0.5, 0.03, 0.25)
        np.testing.assert_allclose(options.implied_vol(prices, 100, strikes, 0.5, 0.03), 0.25, atol=1e-9)
        out = options.implied_vol(pd.Series([8.0, 200.0]), 100, 100, 0.5, 0.03, option=pd.Series(["put", "call"]))
        self.assertAlmostEqual(out[0], options.implied_vol(8.0, 100, 100, 0.5, 0.03, "put"), places=12)
        self.assertTrue(np.isnan(out[1]))  # above the no-arbitrage bound

    def test_family_retrieval_adds_a_specialised_skill(self) -> None:
        import retrieve
        import solve
        lib = solve.Library()
        cards = dict(lib.cards)
        skills = {n: f"{cards.get(n, '')}\n{support.indexed(b)}" for n, b in lib.bodies.items()}
        task = ("Calibrate a Hull-White one-factor model to the zero curve, build a trinomial tree with Arrow-Debreu "
                "prices, and price European swaptions by Jamshidian's decomposition and Bermudan swaptions on the tree.")
        loaded, _, _ = retrieve.pick(task, skills, {})
        self.assertEqual(sorted(loaded), ["fixed-income", "interest-rate-models"])
        plain = ("Compute Black-Scholes prices and the Greeks delta, gamma, vega and theta of European calls and puts "
                 "with a continuous dividend yield.")
        self.assertEqual(retrieve.pick(plain, skills, {})[0], ["derivatives-pricing"])

    def test_year_fraction_card_mentions_intraday(self) -> None:
        import helpers
        card = [line for line in helpers.index("fixed_income").splitlines() if "year_fraction(" in line][0]
        self.assertIn("intraday=True", card)
        self.assertAlmostEqual(fixed_income.year_fraction("2024-01-01T15:30", "2024-01-19T16:00", "ACT/365",
                                                         intraday=True), (18 + 0.5 / 24) / 365, places=12)


if __name__ == "__main__":
    unittest.main()
