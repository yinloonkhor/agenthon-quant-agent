"""7_24a: standard defaults for conventions a task leaves unstated."""
import pathlib
import sys
import unittest

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from helpers import data  # noqa: E402


class LexiconNetCount(unittest.TestCase):
    def test_whole_words_not_substrings(self) -> None:
        pos, neg = ["long", "gain", "buy"], ["short", "risk"]
        # "along"/"again"/"buyer" must not hit; "$long" and "long!" do
        self.assertEqual(data.lexicon_score("Along again a buyer", pos, neg), 0)
        self.assertEqual(data.lexicon_score("$long, long! short-term risk", pos, neg), 0)
        self.assertEqual(data.lexicon_score("Gain gain GAIN; risk", pos, neg), 2)

    def test_unnormalised_and_apostrophes(self) -> None:
        # net count, not (pos-neg)/(pos+neg) nor per word
        self.assertEqual(data.lexicon_score("buy buy buy and hold forever", ["buy"], ["sell"]), 3)
        self.assertEqual(data.lexicon_score("don't sell", ["don"], ["sell"]), 0)

    def test_phrases_and_missing(self) -> None:
        self.assertEqual(data.lexicon_score("a short squeeze is coming", ["short squeeze"], ["short"]), 0)
        self.assertEqual(data.lexicon_score(None, ["a"], ["b"]), 0)
        self.assertEqual(data.lexicon_score(float("nan"), ["a"], ["b"]), 0)
        with self.assertRaises(ValueError):
            data.lexicon_score("x", "good", ["bad"])
        self.assertTrue(np.isfinite(data.lexicon_score("ok", [], [])))


class IpcaAlsDefaults(unittest.TestCase):
    @staticmethod
    def _panel(seed=1, T=60, N=30, L=4, K=2):
        rng = np.random.default_rng(seed)
        Z = rng.standard_normal((T, N, L))
        G = rng.standard_normal((L, K)) * 0.05
        F = rng.standard_normal((T, K)) + 0.2
        return np.einsum("tnl,lk,tk->tn", Z, G, F) + 0.02 * rng.standard_normal((T, N)), Z

    def test_unit_column_start_and_eig_rotation(self) -> None:
        from helpers.regression import ipca_als
        R, Z = self._panel()
        out = ipca_als(R, Z, 2, seed=7)
        F, G = out["factors"], out["gamma"]
        self.assertTrue(out["converged"])
        S = F.T @ F / len(F)
        self.assertAlmostEqual(S[0, 1], 0.0, places=10)
        self.assertGreater(S[0, 0], S[1, 1])
        self.assertTrue((F.mean(axis=0) >= 0).all())
        # the unit-column start fixes the scale: a raw standard-normal start gives a different Gamma norm
        raw = ipca_als(R, Z, 2, seed=7, init="standard_normal")
        self.assertAlmostEqual(out["total_r2"], raw["total_r2"], places=8)
        self.assertGreater(abs(np.linalg.norm(G) / np.linalg.norm(raw["gamma"]) - 1), 0.5)
        # same start passed explicitly reproduces the default exactly
        F0 = np.random.default_rng(7).standard_normal((len(R), 2))
        same = ipca_als(R, Z, 2, seed=None, init=F0 / np.linalg.norm(F0, axis=0))
        np.testing.assert_allclose(same["gamma"], G)
        self.assertEqual(same["iterations"], out["iterations"])

    def test_gamma_orthonormal_and_nan(self) -> None:
        from helpers.regression import ipca_als
        R, Z = self._panel(seed=3)
        out = ipca_als(R, Z, 2, seed=1, normalize="gamma_orthonormal")
        np.testing.assert_allclose(out["gamma"].T @ out["gamma"], np.eye(2), atol=1e-10)
        R[0, 0] = np.nan
        with self.assertRaises(ValueError):
            ipca_als(R, Z, 2, seed=1)


if __name__ == "__main__":
    unittest.main()
