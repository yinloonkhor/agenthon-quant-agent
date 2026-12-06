"""5_9: the VaR/ES sanity check, the value findings that wait for the missing files, the p-value hint for 0 degrees
of freedom, and the "First column header is `X`" header form."""
from __future__ import annotations

import json
import pathlib
import sys
import tempfile
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import support  # noqa: E402

try:
    import pandas as pd  # noqa: F401

    HAVE_STACK = True
except ImportError:
    HAVE_STACK = False

DCC = """# DCC
- **VaR** at the 1% level (expressed as a positive decimal loss)
- **ES** at the 1% level (expected loss conditional on exceeding VaR)

## Output Files

### `/app/output/portfolio_var.csv`
```
date,var_1pct,es_1pct,violation,var_1pct_fhs,es_1pct_fhs
```
"""
QUANTILES = """# Quantiles
Compute the 1% Value-at-Risk and expected shortfall of the returns as return quantiles.
Save `/app/output/risk.json` with keys `var_1pct` and `es_1pct`.
"""
CREDIT = """# Credit
### Step 9: Save Outputs

Save all results to `/app/output/`:

1. **`average_transition_matrix.csv`** — $8 \\times 8$ CSV. First column header
   is `rating`, remaining columns are destination ratings.

2. **`markov_test.csv`** — Columns: `rating`, `chi2_stat`, `df`,
   `p_value`, `reject_H0`.

3. **`summary.json`** — the summary.
"""


def write(out: pathlib.Path, name: str, text: str) -> None:
    (out / name).write_text(text, encoding="utf-8")


def csv(rows: list[tuple]) -> str:
    head = "date,var_1pct,es_1pct,violation,var_1pct_fhs,es_1pct_fhs\n"
    return head + "".join(",".join(str(v) for v in r) + "\n" for r in rows)


@unittest.skipUnless(HAVE_STACK, "pandas is installed in the agent image")
class TestVarEs(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.out = pathlib.Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def problems(self, instruction: str) -> list[str]:
        return [p for p in support.output_problems(self.out, instruction) if "VaR is a loss quantile" in p]

    def test_gain_tail_is_held(self) -> None:  # b3_v5_8_r1: percentile of losses at 1, about -0.03 and -0.0003
        write(self.out, "portfolio_var.csv", csv([(f"2015-01-0{i}", 0.028, 0.033, 0, -0.034, -0.0003)
                                                  for i in range(1, 6)]))
        found = self.problems(DCC)
        self.assertEqual(len(found), 2)
        self.assertTrue(found[0].startswith("portfolio_var.csv: var_1pct_fhs = -0.034"))
        self.assertTrue(all(support.holds_finish(p) for p in found))
        self.assertIn("VaR = -quantile(returns, 1-a) = quantile(losses, a)) and ES >= VaR; check the tail you took",
                      found[0])

    def test_correct_output_is_quiet(self) -> None:
        write(self.out, "portfolio_var.csv", csv([(f"2015-01-0{i}", 0.028, 0.033, 1, 0.029, 0.035)
                                                  for i in range(1, 6)]))
        self.assertEqual(self.problems(DCC), [])

    def test_es_below_var_without_sign_rule(self) -> None:
        instruction = DCC.replace("(expressed as a positive decimal loss)", "")
        self.assertFalse(support.positive_losses(instruction))
        write(self.out, "portfolio_var.csv", csv([(f"2015-01-0{i}", 0.028, 0.033, 0, 0.034, 0.001)
                                                  for i in range(1, 6)]))
        found = self.problems(instruction)
        self.assertEqual(len(found), 1)
        self.assertTrue(found[0].startswith("portfolio_var.csv: es_1pct_fhs = 0.001"))

    def test_return_quantiles_are_quiet(self) -> None:  # negative return quantiles, ES further in the tail
        write(self.out, "risk.json", json.dumps({"var_1pct": -0.031, "es_1pct": -0.042}))
        self.assertFalse(support.positive_losses(QUANTILES))
        self.assertEqual(self.problems(QUANTILES), [])

    def test_json_es_below_var(self) -> None:
        write(self.out, "risk.json", json.dumps({"hist": {"var_99": 0.03, "es_99": 0.02, "var_breaches": 0}}))
        found = self.problems(QUANTILES)
        self.assertEqual(found, [support.VAR_MSG.format(file="risk.json", key="hist.es_99",
                                                        value="0.02 (|ES| < |hist.var_99| = 0.03)")])

    def test_json_negative_with_positive_rule(self) -> None:
        write(self.out, "risk.json", json.dumps({"var_99": -0.03, "es_99": 0.04, "n_var_breaches": 0,
                                                 "kupiec_p_value": 0.5, "portfolio_variance": 0.0}))
        found = self.problems(DCC)
        self.assertEqual(len(found), 1)
        self.assertTrue(found[0].startswith("risk.json: var_99 = -0.03 — VaR is a loss quantile"))

    def test_names(self) -> None:
        for name in ("var_99", "VaR", "var_1pct_fhs", "portfolio_var_99", "hist.var_95"):
            self.assertEqual(support._risk_kind(name), "var", name)
        for name in ("es_97_5", "cvar", "expected_shortfall", "CVaR_99", "es_1pct_fhs"):
            self.assertEqual(support._risk_kind(name), "es", name)
        for name in ("variance", "var_breaches", "n_var_violations", "var_ratio", "forward_var", "cond_var",
                     "var_confidence", "covar", "kupiec_p", "component_var_aapl", "var_return_quantile"):
            self.assertIsNone(support._risk_kind(name), name)
        self.assertIn("es_99_hist", support._es_twins("var_99_hist"))

    def test_not_a_risk_task(self) -> None:  # no VaR or expected shortfall in the task: nothing
        write(self.out, "risk.json", json.dumps({"var_99": -0.03, "es_99": 0.01}))
        self.assertEqual(self.problems("# Variance\nSave `/app/output/risk.json` as positive numbers.\n"), [])

    def test_clamp_allows_zero(self) -> None:
        text = DCC + "\nClamp to zero (no negative losses).\n"
        write(self.out, "risk.json", json.dumps({"var_99": 0.0, "es_99": 0.0}))
        self.assertEqual(self.problems(text), [])


@unittest.skipUnless(HAVE_STACK, "pandas is installed in the agent image")
class TestCreditHolds(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.out = pathlib.Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_first_column_header(self) -> None:
        specs = support.csv_header_specs(CREDIT)
        self.assertEqual(specs["average_transition_matrix.csv"], (["rating"], "subset"))
        listed = support.csv_header_specs("## Outputs\n`/app/output/m.csv` columns:\n\n`id,b,c`\n\n"
                                          "The first column is `key`.\n")
        self.assertEqual(listed["m.csv"], (["id", "b", "c"], "subset"))  # a header the task gives in full wins
        self.assertEqual(support.csv_header_specs("Save `/app/output/m.csv`. The first column named `id` holds "
                                                  "the key.\n")["m.csv"], (["id"], "subset"))

    def test_missing_rating_and_wait_for_missing_files(self) -> None:  # 5_8 credit migration, msg 21
        write(self.out, "average_transition_matrix.csv", ",AAA,AA\nAAA,0.9,0.1\nAA,0.1,0.9\n")
        write(self.out, "markov_test.csv", "rating,chi2_stat,df,p_value,reject_H0\nAAA,0.0,0,,False\n"
                                           "AA,3.2,2,0.2,False\nA,4.1,2,0.13,False\n")
        found = support.output_problems(self.out, CREDIT)
        self.assertIn("1 of 3 files named in the task are not saved yet: summary.json", found)
        self.assertIn("average_transition_matrix.csv: header lacks the task's column(s) 'rating'", found)
        p = next(p for p in found if p.startswith("markov_test.csv: column p_value"))
        self.assertTrue(p.endswith("a test with 0 degrees of freedom has p_value 1.0, never NaN"
                                   " (fix after the missing files are saved)"))
        self.assertTrue(all(support.holds_finish(f) for f in found))
        header = next(f for f in found if "header lacks" in f)
        self.assertNotIn(support.AFTER_MISSING, header)

    def test_no_suffix_when_all_saved(self) -> None:
        write(self.out, "average_transition_matrix.csv", "rating,AAA,AA\nAAA,0.9,0.1\nAA,0.1,0.9\n")
        write(self.out, "markov_test.csv", "rating,chi2_stat,df,p_value,reject_H0\nAAA,0.0,0,,False\n"
                                           "AA,3.2,2,0.2,False\nA,4.1,2,0.13,False\n")
        write(self.out, "summary.json", json.dumps({"n": 1}))
        found = support.output_problems(self.out, CREDIT)
        self.assertEqual(len(found), 1)
        self.assertTrue(found[0].endswith("never NaN"))

    def test_value_level(self) -> None:
        self.assertFalse(support.value_level("a.csv is empty"))
        self.assertFalse(support.value_level("a.csv: header differs from the task's: column 1 is 'x'"))
        self.assertTrue(support.value_level("a.json: x is NaN (fine only where the task asks for it)"))


if __name__ == "__main__":
    unittest.main()


def test_hedge_pnl_far_above_the_premium_holds():  # 5_10
    task = "Delta-hedge a short call option daily and report the hedging P&L."
    data = {"t0": {"price": 8.75}, "simulations": [{"freq_days": 1, "hedging_pnl": -1.4},
                                                   {"freq_days": 5, "hedging_pnl": -124.7}]}
    found = support.hedge_pnl_problems({"results.json": data}, task)
    assert len(found) == 1 and "simulations[1].hedging_pnl" in found[0] and support.holds_finish(found[0])
    data["simulations"][0]["hedging_pnl"] = -16.4  # the sold call booked as cash = -premium
    assert len(support.hedge_pnl_problems({"results.json": data}, task)) == 1
    data["simulations"][0]["hedging_pnl"], data["simulations"][1]["hedging_pnl"] = 1.5, 2.5
    assert support.hedge_pnl_problems({"results.json": data}, task) == []
    assert support.hedge_pnl_problems({"results.json": {"price": 1.0, "pnl": 50.0}}, "Backtest P&L of a strategy.") == []


def test_svi_fit_recovers_a_smile_and_keeps_a_positive():  # 5_10 (dupire: a saved as 0 with bounds (0, None))
    import numpy as np
    from helpers.options import svi_fit, svi_raw

    k = np.linspace(-0.4, 0.3, 25)
    fit = svi_fit(k, svi_raw(k, 0.02, 0.1, -0.6, 0.02, 0.15))
    assert fit["rmse"] < 1e-4 and fit["a"] > 0 and fit["min_w"] >= 0
    assert svi_fit(k, np.full(25, 0.01))["a"] >= 1e-6


def test_es_equal_to_var_and_swapped_alpha_beta_are_flagged():  # 5_10
    task = "Compute VaR and expected shortfall (ES) of the aggregate loss."
    data = {"gamma": {"0.95": {"var": 129136.1, "es": 129139.6}, "0.99": {"var": 142679.7, "es": 142686.2}},
            "pareto": {"0.95": {"var": 47289.4, "es": 47289.4}}}
    found = support.var_es_problems({"fft.json": data}, {}, task)
    assert any("equal to" in f for f in found) and all(support.holds_finish(f) for f in found)
    data["gamma"]["0.95"]["es"], data["gamma"]["0.99"]["es"], data["pareto"]["0.95"]["es"] = 137938.8, 150213.9, 51498.1
    assert support.var_es_problems({"fft.json": data}, {}, task) == []
    fits = {k: {"alpha": 0.8, "beta": 0.0003} for k in ("EFA", "TLT", "GLD")}
    found = support.alpha_beta_problems({"results.json": {"market_model_betas": fits}}, {})
    assert len(found) == 1 and support.holds_finish(found[0])
    fits = {k: {"alpha": 0.0003, "beta": 0.8} for k in ("EFA", "TLT", "GLD")}
    assert support.alpha_beta_problems({"results.json": {"market_model_betas": fits}}, {}) == []


def test_hull_white_helpers_match_the_curve():  # 5_10
    from helpers.fixed_income import hw_bond, hw_swaption_jamshidian, hw_tree, hw_tree_swaption, log_linear_curve

    c = log_linear_curve([1, 2, 3, 5], [0.97, 0.94, 0.91, 0.85])
    assert abs(hw_bond(c, 0.1, 0.01, 0, 3, c.f(0)) - 0.91) < 1e-12
    tr = hw_tree(c, 0.1, 0.01, 0.25, 12)
    assert abs(tr["Q"][8].sum() - 0.94) < 1e-12 and abs(tr.P(2.0) - 0.94) < 1e-12 and abs(tr.P(0, 2.0) - 0.94) < 1e-12
    assert tr.Q is tr["Q"]
    pays, cps = [2.5, 3.0], [0.0175, 1.0175]
    ana, _ = hw_swaption_jamshidian(c, 0.1, 0.01, 2.0, pays, cps)
    eu = hw_tree_swaption(tr, [2.0], pays, cps)
    berm = hw_tree_swaption(tr, [2.0, 2.5], pays, cps)
    assert abs(eu - ana) < 0.05 * ana and berm >= eu - 1e-12


def test_5_12_checks_flag_their_cases():  # 5_12
    assert support.vol_scale_problems({"s.json": {"garch_vol": {"value": 25.6}}}, {})
    assert not support.vol_scale_problems({"s.json": {"garch_vol": {"value": 0.256}, "volume": 1e6}}, {})
    found = support.method_agreement_problems({"g.json": {"delta": {"fd": 0.587, "pathwise": 0.586, "lr": 0.0001}}})
    assert found and "lr" in found[0] and support.holds_finish(found[0])
    assert not support.method_agreement_problems({"g.json": {"delta": {"fd": 0.587, "pathwise": 0.586, "lr": 0.59}}})
    ledger = pd.DataFrame({"type": ["BUY", "SELL", "BUY"], "exec_date": ["2020-01-02", "2020-03-17", "2020-03-17"]})
    assert support.ledger_problems({"trades.csv": ledger})
    assert not support.ledger_problems({"trades.csv": ledger.iloc[:2]})
    assert support.hit_rate_problems({"r.json": {"hit_rate": 0.026}}) and not support.hit_rate_problems(
        {"r.json": {"hit_rate": 0.52}})
    assert support.month_date_problems({"r.json": {"period_end_date": "January 31, 2025"}}, "dates as strings")
    task = "## Output\n- `n_oos_months_model_{a,b,c}`: months used"
    assert support.brace_key_problems({"r.json": {"n_oos_months_a": 1}}, task)
    assert not support.brace_key_problems({"r.json": {f"n_oos_months_model_{x}": 1 for x in "abc"}}, task)
    recs = [{"id": "A", "accrued": 1.2, "ytm": 0.04}, {"id": "B", "accrued": 0.8, "ytm": 0.05},
            {"id": "FRN", "accrued": 0.0, "ytm": 0.0}]
    assert support.zero_record_problems({"b.json": {"bonds": recs}})


def test_5_12_script_lints(tmp_path=None):
    import tempfile

    d = pathlib.Path(tempfile.mkdtemp())
    (d / "a.py").write_text("mu = r - q - 0.5 * sigma**2\ndrift = mu\nstep = (drift - 0.5*sigma**2)*dt\n")
    (d / "b.py").write_text("def price(s, rng):\n    z = rng.standard_normal(10)\n    return s * z.mean()\n"
                            "rng = np.random.default_rng(0)\nup = price(s + h, rng)\ndn = price(s - h, rng)\n")
    (d / "c.py").write_text("mu = r - q - 0.5 * sigma**2\nstep = mu * dt + sigma * z\n")
    found = support.script_problems([d / "a.py", d / "b.py", d / "c.py"])
    assert any("convexity" in f for f in found) and any("same draws" in f for f in found)
    assert support.script_problems([d / "c.py"]) == []


def test_5_12_helpers():
    import numpy as np
    from scipy import stats

    from helpers.copula import kendall_tau_to_param
    from helpers.risk import compound_poisson_fft, discrete_var_es
    from helpers.sec import _ixt_date

    assert kendall_tau_to_param(0.5, "student_t") == kendall_tau_to_param(0.5, "t")
    r = compound_poisson_fft(50, stats.pareto(3, scale=500).cdf)
    var, es = discrete_var_es(r["x"], r["pmf"] / r["pmf"].sum(), 0.99, "above_var")
    assert abs(es - 57000) / 57000 < 0.01 and r["lost_mass"] < 1e-6 and np.all(r["pmf"] >= 0)
    assert _ixt_date("January 31, 2025", "ixt:date-monthname-day-year-en") == "2025-01-31"


def test_6_1_checks():  # 6_1
    assert support.kappa_problems({"r.json": {"ou_kappa": -292.1}}) and not support.kappa_problems(
        {"r.json": {"ou_kappa": 25.0, "kappa_sens": -8.0}})
    zeros = {f"f{i}": 0 for i in range(6)} | {"g": 1.5, "h": 2.0}
    assert support.zero_file_problems({"r.json": zeros}) and not support.zero_file_problems(
        {"r.json": {"a": 0, "b": 1.0, "c": 2.0, "n_trades": 0}})
    one = pd.DataFrame({"method": ["Normal"], "alpha": [0.95], "var_dollar": [19162.24]})
    ten = pd.DataFrame({"method": ["Normal"], "alpha": [0.95], "var_dollar": [53337.57]})
    task = "For parametric methods (Normal, Student-t, EWMA): scale the 1-day VaR by sqrt(10)."
    assert support.sqrt_scale_problems({"var_1day.csv": one, "var_10day.csv": ten}, task)
    ten["var_dollar"] = 19162.24 * 10 ** 0.5
    assert not support.sqrt_scale_problems({"var_1day.csv": one, "var_10day.csv": ten}, task)
    assert support.omega_unit_problems({"g.json": {"omega": 0.0217, "persistence": 0.95,
                                                   "long_run_variance": 4.34e-5}})
    assert not support.omega_unit_problems({"g.json": {"omega": 2.17e-6, "persistence": 0.95,
                                                       "long_run_variance": 4.34e-5}})


def test_6_1_script_lints():
    import tempfile

    d = pathlib.Path(tempfile.mkdtemp())
    (d / "f.py").write_text("if corr < 0:\n    loadings = -loadings\npc = x.dot(loadings)\nif corr < 0:\n    pc = -pc\n")
    (d / "n.py").write_text("strategy_returns = np.nan_to_num(strategy_returns)\n")
    (d / "ok.py").write_text("returns = returns.fillna(0)\nif corr < 0:\n    loadings = -loadings\n")
    found = support.script_problems([d / "f.py", d / "n.py"])
    assert any("applied twice" in f for f in found) and any("portfolio series" in f for f in found)
    assert support.script_problems([d / "ok.py"]) == []


def test_6_1_helpers():
    import numpy as np

    from helpers.regression import pca, pca_transform
    from helpers.sec import _ixt_bool

    X = np.random.default_rng(0).normal(size=(40, 4))
    fit = pca(X, standardize=True, ddof=0, n_components=1, sign_rule=("corr_with_col", 0))
    assert np.allclose(pca_transform(fit, X)[:, 0], fit["scores"][:, 0])
    assert _ixt_bool("\u2612", "ixt-sec:boolballotbox") is True and _ixt_bool("\u2610", "ixt-sec:boolballotbox") is False
    assert _ixt_bool("Yes", "ixt:date") is None


def test_6_1_listed_keys_and_list_members():
    task = "keyed by copula name (lowercase: `gaussian`, `student_t`, `clayton`, `gumbel`, `frank`)"
    data = {k: {"p": 1.0} for k in ("gaussian", "t", "clayton", "gumbel", "frank")}
    assert support.listed_key_problems({"p.json": data}, task)
    data["student_t"] = data.pop("t")
    assert not support.listed_key_problems({"p.json": data}, task)
    assert not support.listed_key_problems({"c.json": {"a": 0.1, "sigma": 0.01, "caplets": []}},
                                           "keys `a`, `sigma`, `rmse`, `ok`, `x`, `y`")
    found = support.notional_scale_problems({"s.json": {"var_range_99": [0.0210562605841731, 0.03]}},
                                            {"v.csv": pd.DataFrame({"var_dollar": [21056.2605841731]})},
                                            "VaR on the $1,000,000 portfolio")
    assert found and support.holds_finish(found[0])


def test_6_2_task_script_lints():
    import tempfile

    d = pathlib.Path(tempfile.mkdtemp())
    (d / "k.py").write_text("port_var = f @ cov @ f\nresults = {'portfolio_var_full': port_var}\n")
    (d / "ok.py").write_text("from scipy.stats import norm\nz = norm.ppf(conf)\nport_var = z * vol * n\n"
                             "results = {'portfolio_var': port_var}\n")
    (d / "lag.py").write_text("sig = r.rolling(60).mean().shift(1)\nfor i in range(61, n):\n    s = sig.iloc[i - 1]\n")
    (d / "bar.py").write_text("def down_and_out_call(S, K, B):\n    return S - K\nprice = down_and_out_call(1, 1, 1)\n")
    task = "Compute the parametric VaR at the confidence level of a barrier down-and-out call."
    assert any("Value-at-Risk" in f for f in support.task_script_problems([d / "k.py"], task))
    assert support.task_script_problems([d / "ok.py"], task) == []
    assert any("double lag" in f for f in support.task_script_problems([d / "lag.py"], task))
    assert any("own barrier closed form" in f for f in support.task_script_problems([d / "bar.py"], task))
    (d / "rf.py").write_text("ex = rets - rf_daily\nsharpe = ex.mean() / ex.std()\nout = {'sharpe_full': sharpe}\n")
    assert support.task_script_problems([d / "rf.py"], "Do NOT subtract risk-free rate from the numerator.") == []  # 6_3: lint off
    assert support.task_script_problems([d / "rf.py"], "Sharpe ratio of the strategy.") == []


def test_6_2_zero_price():
    grid = pd.DataFrame({"levy_arith": [5.1, 4.2, 0.0, 3.3, 2.9, 6.0], "geo_price": [5.0, 4.1, 2.5, 3.2, 2.8, 5.9]})
    assert support.zero_price_problems({"prices.csv": grid})
    grid.loc[2, "levy_arith"] = 3.0
    assert not support.zero_price_problems({"prices.csv": grid})
