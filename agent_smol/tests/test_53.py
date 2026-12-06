"""5_3: general helpers (parse dates once, update a JSON file key by key, a self-financing cash ledger, OLS with named
coefficients) and the report-only check for a params key the task names but the final script never uses."""
from __future__ import annotations

import contextlib
import io
import json
import math
import pathlib
import sys
import tempfile
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import support  # noqa: E402

try:
    import numpy as np
    import pandas as pd

    HAVE_PANDAS = True
except ImportError:
    HAVE_PANDAS = False


@unittest.skipUnless(HAVE_PANDAS, "needs pandas")
class ParseDatesOnce(unittest.TestCase):
    def test_parses_strings_with_format(self):
        from helpers.data import parse_dates_once

        out = parse_dates_once(pd.Series(["01/02/2024", "03/04/2024"]), formats="%d/%m/%Y")
        self.assertEqual(out.iloc[0], pd.Timestamp("2024-02-01"))
        self.assertEqual(out.iloc[1], pd.Timestamp("2024-04-03"))

    def test_already_parsed_passes_through(self):
        from helpers.data import parse_dates_once

        first = parse_dates_once(pd.Series(["2024-01-02", "2024-01-03"]))
        again = parse_dates_once(first, formats="%d/%m/%Y")  # a wrong format must not touch parsed values
        self.assertIs(again, first)
        self.assertFalse(again.isna().any())

    def test_frame_column_and_formats_in_order(self):
        from helpers.data import parse_dates_once

        df = pd.DataFrame({"d": ["2024-01-02", "02/01/2024"], "x": [1, 2]})
        out = parse_dates_once(df, "d", formats=["%Y-%m-%d", "%d/%m/%Y"])
        self.assertEqual(list(out["d"]), [pd.Timestamp("2024-01-02"), pd.Timestamp("2024-01-02")])
        self.assertEqual(df["d"].iloc[0], "2024-01-02")  # the input frame is not changed

    def test_reports_nat(self):
        from helpers.data import parse_dates_once

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            out = parse_dates_once(pd.Series(["2024-01-02", "garbage", None], name="d"), formats="%Y-%m-%d")
        self.assertEqual(int(out.isna().sum()), 2)
        self.assertIn("1 of 2 non-missing values of 'd' became NaT", buf.getvalue())
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            parse_dates_once(pd.Series(["2024-01-02"]), formats="%d/%m/%Y")
        self.assertIn("all 1", buf.getvalue())

    def test_quiet_when_clean_and_refuses_numbers(self):
        from helpers.data import parse_dates_once

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            parse_dates_once(pd.Series(["2024-01-02"]))
        self.assertEqual(buf.getvalue(), "")
        with self.assertRaises(ValueError):
            parse_dates_once(pd.Series([1700000000, 1700000060]))
        with self.assertRaises(ValueError):
            parse_dates_once(pd.DataFrame({"d": ["2024-01-02"]}))


@unittest.skipUnless(HAVE_PANDAS, "needs pandas")
class UpdateJson(unittest.TestCase):
    def test_nested_keys_and_plain_numbers(self):
        from helpers.data import update_json

        path = pathlib.Path(tempfile.mkdtemp()) / "sub" / "results.json"
        update_json(path, "a.b", np.float64(1.5))
        update_json(path, ("var", "0.99"), np.array([1, 2], dtype=np.int64))
        data = update_json(path, "a.c", {"n": np.int32(3), "ok": np.bool_(True)})
        saved = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(saved, data)
        self.assertEqual(saved, {"a": {"b": 1.5, "c": {"n": 3, "ok": True}}, "var": {"0.99": [1, 2]}})
        self.assertIsInstance(saved["a"]["b"], float)
        self.assertEqual([p.name for p in path.parent.iterdir()], ["results.json"])  # no temp file left

    def test_refuses_non_object_and_unknown_types(self):
        from helpers.data import update_json

        path = pathlib.Path(tempfile.mkdtemp()) / "r.json"
        update_json(path, "a", 1)
        with self.assertRaises(ValueError):
            update_json(path, "a.b", 2)  # a is a number, not an object
        with self.assertRaises(TypeError):
            update_json(path, "c", object())
        self.assertEqual(json.loads(path.read_text(encoding="utf-8")), {"a": 1})


@unittest.skipUnless(HAVE_PANDAS, "needs numpy")
class CashLedgerTest(unittest.TestCase):
    def test_trades_fees_and_value(self):
        from helpers.performance import cash_ledger

        book = cash_ledger(cash=100.0)
        book.trade(2, 10.0, fee=1.0)  # buy: cash 100 - 20 - 1
        self.assertAlmostEqual(book.cash, 79.0)
        book.trade(-1, 12.0, fee=0.5)  # sell: cash + 12 - 0.5
        self.assertAlmostEqual(book.cash, 90.5)
        self.assertAlmostEqual(book.value(11.0), 90.5 + 11.0)
        self.assertAlmostEqual(book.fees, 1.5)
        with self.assertRaises(ValueError):
            book.trade(1, 10.0, fee=-1.0)

    def test_accrue_and_assets(self):
        from helpers.performance import cash_ledger

        book = cash_ledger(cash=-50.0, rate=0.05, dt=0.5)
        book.accrue()
        self.assertAlmostEqual(book.cash, -50.0 * math.exp(0.025))
        book.trade(1, 5.0, asset="A")
        with self.assertRaises(ValueError):
            book.value(5.0)
        with self.assertRaises(KeyError):
            book.value({"B": 1.0})
        self.assertAlmostEqual(book.value({"A": 6.0}), book.cash + 6.0)


@unittest.skipUnless(HAVE_PANDAS, "needs pandas")
class OlsNamed(unittest.TestCase):
    def test_intercept_and_slopes_by_name(self):
        from helpers.regression import ols_named

        rng = np.random.default_rng(0)
        X = pd.DataFrame({"mkt": rng.standard_normal(200), "smb": rng.standard_normal(200)})
        y = 0.01 + 1.2 * X["mkt"] - 0.3 * X["smb"] + 1e-6 * rng.standard_normal(200)
        fit = ols_named(y, X)
        self.assertAlmostEqual(fit["alpha"], 0.01, places=5)
        self.assertAlmostEqual(fit["betas"]["mkt"], 1.2, places=5)
        self.assertAlmostEqual(fit["betas"]["smb"], -0.3, places=5)
        self.assertGreater(fit["r2"], 0.999)
        self.assertEqual(fit["n"], 200)

    def test_names_for_arrays_and_no_constant(self):
        from helpers.regression import ols_named

        x = np.arange(10.0)
        self.assertEqual(list(ols_named(2 * x + 1, x)["betas"]), ["x"])
        fit = ols_named(2 * x, np.column_stack([x, x ** 2]), add_const=False)
        self.assertIsNone(fit["alpha"])
        self.assertEqual(list(fit["betas"]), ["x1", "x2"])
        self.assertAlmostEqual(fit["betas"]["x1"], 2.0)
        with self.assertRaises(ValueError):
            ols_named(pd.Series(x, index=range(1, 11)), pd.Series(x, name="m"))

    def test_listing_states_the_conventions(self):
        import helpers

        text = helpers.index("regression") + helpers.index("data") + helpers.index("performance")
        self.assertIn("ols_named(y, X, add_const=True): OLS with every coefficient named so the intercept and the "
                      "slopes are never swapped", text)
        self.assertIn('Returns {"alpha": float', text)
        self.assertIn("parse_dates_once(series_or_frame, column=None, formats=None, utc=None): Parse dates once: "
                      "values already datetime64 pass through unchanged", text)
        self.assertIn("update_json(path, key_path, value): Set one nested key", text)
        self.assertIn("cash_ledger(cash=0.0, rate=0.0, dt=0.0): A self-financing cash book in which every trade "
                      "moves cash by its notional plus its fee", text)


BARRIER_TASK = """Compute a VaR for a portfolio of `n_contracts` options. The bump sizes are pinned in `params.json`:
`fd_dS_pct` and `fd_dsigma`. Inputs: `S0`, `K`, `B`, `r`, `T`, `confidence_level`, `n_contracts`."""
BARRIER_PARAMS = {"S0": 155.1, "K": 152.0, "B": 111.05, "r": 0.0121, "T": 0.5, "confidence_level": 0.99,
                  "n_contracts": 50, "fd_dS_pct": 0.01, "fd_dsigma": 0.01, "seed": 7, "description": "x"}
BARRIER_SCRIPT = """import json
params = json.load(open('/app/data/params.json'))
S0, K, B = params['S0'], params['K'], params['B']
r = params['r']; T = params['T']
z = params['confidence_level']
n_contracts = params['n_contracts']
dS = params['fd_dS_pct'] * S0
ds = params['fd_dsigma']
price = f(S0, K, B, r, T)
portfolio_value = n_contracts * price
var = z * dS * ds
json.dump({'portfolio_var': var, 'price': price}, open('/app/output/results.json', 'w'))
"""


class UnusedParams(unittest.TestCase):
    def test_fires_on_a_value_that_feeds_nothing(self):
        found = support.unused_params(BARRIER_SCRIPT, BARRIER_PARAMS, BARRIER_TASK)
        self.assertEqual(found, ["check: params key 'n_contracts' (named in the task) is never used in your script"])
        self.assertFalse(any(support.holds_finish(p) for p in found))  # report only

    def test_quiet_when_used(self):
        script = BARRIER_SCRIPT.replace("'price': price}", "'price': price, 'value': portfolio_value}")
        self.assertEqual(support.unused_params(script, BARRIER_PARAMS, BARRIER_TASK), [])
        printed = BARRIER_SCRIPT + "print(portfolio_value)\n"
        self.assertEqual(support.unused_params(printed, BARRIER_PARAMS, BARRIER_TASK), [])

    def test_absent_from_text(self):
        script = BARRIER_SCRIPT.replace("n_contracts = params['n_contracts']\n", "").replace(
            "n_contracts * price", "50 * price")
        found = support.unused_params(script, BARRIER_PARAMS, BARRIER_TASK)
        self.assertEqual(len(found), 1)
        self.assertIn("'n_contracts'", found[0])

    def test_conservative(self):
        # keys the task does not name, skip-list keys, non-numbers, values 0 and 1 and short bare words never fire
        params = {"lookback_days": 20, "seed": 3, "notes": "x", "levels": [0.95], "horizon_years": 1, "Q": 5.0}
        task = "Use seed 3, a horizon_years of one and Q as you like; levels are given."
        self.assertEqual(support.unused_params("print(1)\n", params, task), [])
        self.assertEqual(support.unused_params("", BARRIER_PARAMS, BARRIER_TASK), [])

    def test_unparsable_script_falls_back_to_text(self):
        script = "x = params['n_contracts'\n"  # syntax error: the text mentions the key, so it counts as used
        task = "Use `n_contracts`."
        self.assertEqual(support.unused_params(script, {"n_contracts": 50}, task), [])
        self.assertEqual(len(support.unused_params("x = (\n", {"n_contracts": 50}, task)), 1)

    def test_params_json_reads_param_and_config_files(self):
        root = pathlib.Path(tempfile.mkdtemp())
        (root / "environment" / "data").mkdir(parents=True)
        (root / "environment" / "data" / "params.json").write_text('{"a_b": 2}', encoding="utf-8")
        (root / "environment" / "data" / "config.json").write_text('{"c_d": 3}', encoding="utf-8")
        (root / "environment" / "data" / "prices.json").write_text('{"e_f": 4}', encoding="utf-8")
        self.assertEqual(support.params_json(root), {"a_b": 2, "c_d": 3})


if __name__ == "__main__":
    unittest.main()
