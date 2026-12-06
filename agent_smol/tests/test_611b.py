"""6_11b: spec-following checks: an indented header line after "with columns:", JSON examples with bare type words
(`float`, `[float x 12]`, a middle "..."), a missing example key the task's text names, "exactly these keys" lists, and
keys of a {a,b,c} variant the task names for one value only."""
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


def out_dir(files: dict) -> pathlib.Path:
    out = pathlib.Path(tempfile.mkdtemp())
    for name, content in files.items():
        (out / name).write_text(content if isinstance(content, str) else json.dumps(content), encoding="utf-8")
    return out


TRADES = """# Backtest

## Output Files

### 4b. Trades CSV

Save to `/app/output/trades.csv` with columns:

    ticker,type,signal_date,exec_date,price,shares,pnl

- `ticker` is always "AAPL"

### 4c. Daily Portfolio CSV

Save to `/app/output/daily_portfolio.csv` with columns:

    date,cumulative_return

The chart is saved to:

    /app/output/chart.html
"""

SECTORS = """# Attribution

Sectors are XLK, XLF and cash. Each sector's annual total, with CASH appearing only in allocation.

## Output

Save `/app/output/results.json`:

```json
{
  "portfolio_return": float,
  "monthly_allocation": [float x 12],
  "sector_allocation": {"XLK": float, "XLF": float, "CASH": float},
  "sector_selection": {"XLK": float, ...},
  "weights": {"XLK": float, ..., "CASH": float}
}
```
"""

EXACT = """# Task

## Outputs

### 1. `/app/output/results.json`

Write a JSON object with exactly these keys:

```json
{
  "num_rows": <int>,
  "sharpe": <float>
}
```

### 2. `/app/output/summary.json`

`winners` must be an object with scalar values for exactly these keys: `largest`, `smallest`, and `median`.

### 3. `/app/output/stats.json`

Write a JSON object with exactly these keys:

- `task_id`
- `n_rows`
"""

VARIANT = """# FMB

## Outputs (written to `/app/output/`)

### `fmb_results.json` - flat JSON

- `task_id`, `nw_lag`.
- Counts: `n_months_model_{a,b,c}` (per-model counts).
- Model C slope summaries: `avg_beta_model_c_<signal>` and `tstat_model_c_<signal>` for each signal.

### `coefficients.csv`

Columns: `date`, `model`, `alpha`.
"""


@unittest.skipUnless(HAVE_STACK, "pandas not installed")
class IndentedHeader(unittest.TestCase):
    def test_spec_read(self):
        specs = support.csv_header_specs(TRADES)
        self.assertEqual(specs["trades.csv"][0], ["ticker", "type", "signal_date", "exec_date", "price", "shares",
                                                  "pnl"])
        self.assertEqual(specs["daily_portfolio.csv"][0], ["date", "cumulative_return"])

    def test_missing_columns_hold(self):
        out = out_dir({"trades.csv": "ticker,type,signal,date,price,shares,pnl\nAAPL,BUY,1,2,3,4,\n",
                       "daily_portfolio.csv": "date,cumulative_return\n2020-01-01,1.0\n", "chart.html": "<p/>"})
        problems = support.output_problems(out, TRADES)
        hit = [p for p in problems if p.startswith("trades.csv: header lacks")]
        self.assertEqual(len(hit), 1)
        self.assertIn("signal_date", hit[0])
        self.assertTrue(support.holds_finish(hit[0]))
        self.assertFalse(any(p.startswith("daily_portfolio.csv") for p in problems))

    def test_correct_and_extra_columns_pass(self):
        out = out_dir({"trades.csv": "ticker,type,signal_date,exec_date,price,shares,pnl,note\nAAPL,BUY,1,2,3,4,,x\n",
                       "daily_portfolio.csv": "date,cumulative_return\n2020-01-01,1.0\n", "chart.html": "<p/>"})
        self.assertFalse([p for p in support.output_problems(out, TRADES) if support.holds_finish(p)])

    def test_not_after_colon_paragraph(self):
        text = "Save `/app/output/a.csv`.\n\nSome text here.\n\n    x,y,z\n"
        self.assertNotIn("a.csv", support.csv_header_specs(text))


class BareTypeExamples(unittest.TestCase):
    def test_parses(self):
        templates = support.json_templates(SECTORS)
        self.assertEqual(len(templates), 1)
        name, value = templates[0]
        self.assertEqual(name, "results.json")
        self.assertEqual(value["monthly_allocation"], [0])
        self.assertEqual(set(value["sector_allocation"]), {"XLK", "XLF", "CASH"})
        self.assertEqual(set(value["weights"]), {"XLK", "CASH"})

    def test_strings_untouched(self):
        self.assertEqual(support._bare_types('{"int": "a float value", "b": int, "c": string, "d": bool}'),
                         '{"int": "a float value", "b": 0, "c": "", "d": true}')

    def test_named_missing_key_holds(self):
        good = {"portfolio_return": 0.1, "monthly_allocation": [0.0] * 12,
                "sector_allocation": {"XLK": 0.1, "XLF": 0.2, "CASH": 0.0}, "sector_selection": {"XLK": 0.1},
                "weights": {"XLK": 0.5, "CASH": 0.5}}
        self.assertFalse([p for p in support.output_problems(out_dir({"results.json": good}), SECTORS)
                          if support.holds_finish(p)])
        bad = dict(good, sector_allocation={"XLK": 0.1, "XLF": 0.2})
        problems = support.output_problems(out_dir({"results.json": bad}), SECTORS)
        hit = [p for p in problems if "sector_allocation" in p]
        self.assertEqual(len(hit), 1)
        self.assertIn("'CASH'", hit[0])
        self.assertTrue(support.holds_finish(hit[0]))

    def test_unnamed_or_schematic_key_does_not_hold(self):
        self.assertFalse(support._named_in_prose("XLZ", SECTORS))
        self.assertFalse(support._named_in_prose("name", "Each row has a name and a value."))
        self.assertTrue(support._named_in_prose("name", "The `name` field is the ticker."))
        self.assertFalse(support._named_in_prose("CASH", "```json\n{\"CASH\": 1}\n```"))


class ExactKeys(unittest.TestCase):
    def test_specs(self):
        jsons = {"results.json": {}, "summary.json": {}, "stats.json": {}}
        specs = support.exact_key_specs(EXACT, jsons)
        self.assertIn(("results.json", None, ["num_rows", "sharpe"]), specs)
        self.assertIn(("summary.json", "winners", ["largest", "smallest", "median"]), specs)
        self.assertIn(("stats.json", None, ["task_id", "n_rows"]), specs)

    def test_extra_and_missing(self):
        jsons = {"results.json": {"num_rows": 3, "sharpe": 1.0, "sortino": 2.0},
                 "summary.json": {"winners": {"largest": "A", "smallest": "B"}},
                 "stats.json": {"task_id": "x", "n_rows": 3}}
        problems = support.exact_key_problems(jsons, EXACT)
        self.assertEqual(len(problems), 2)
        self.assertTrue(problems[0].startswith("results.json: key(s) 'sortino' are not in the task's list"))
        self.assertTrue(problems[1].startswith("summary.json: winners: key(s) 'median' are missing"))
        self.assertTrue(all(support.holds_finish(p) for p in problems))

    def test_exact_passes(self):
        jsons = {"results.json": {"num_rows": 3, "sharpe": 1.0},
                 "summary.json": {"winners": {"largest": "A", "smallest": "B", "median": "C"}, "other": 1},
                 "stats.json": {"task_id": "x", "n_rows": 3}}
        self.assertEqual(support.exact_key_problems(jsons, EXACT), [])

    def test_incomplete_example_is_not_a_list(self):
        text = "### `/app/output/r.json`\n\nWrite a JSON object with exactly these keys:\n\n```json\n" \
               "{\n  \"a\": 1,\n  ...\n}\n```\n"
        self.assertEqual(support.exact_key_specs(text, {"r.json": {}}), [])

    def test_without_exactly_nothing(self):
        text = "### `/app/output/r.json`\n\nWrite a JSON object with these keys: `a`, `b`.\n"
        self.assertEqual(support.exact_key_problems({"r.json": {"a": 1, "b": 2, "c": 3}}, text), [])


class VariantKeys(unittest.TestCase):
    BASE = {"task_id": "x", "nw_lag": 6, "n_months_model_a": 1, "n_months_model_b": 1, "n_months_model_c": 1,
            "avg_beta_model_c_ret_12_7": 0.1, "tstat_model_c_ret_12_7": 2.0}

    def test_variant_extra_holds(self):
        data = dict(self.BASE, avg_beta_model_a_ret_12_7=0.2, tstat_model_b_ret_12_7=1.0)
        problems = support.variant_key_problems({"fmb_results.json": data}, VARIANT)
        self.assertEqual(len(problems), 1)
        self.assertIn("'avg_beta_model_a_ret_12_7'", problems[0])
        self.assertTrue(support.holds_finish(problems[0]))

    def test_listed_keys_pass(self):
        self.assertEqual(support.variant_key_problems({"fmb_results.json": dict(self.BASE)}, VARIANT), [])

    def test_other_extras_ignored(self):
        data = dict(self.BASE, n_input_rows=10, note="x")
        self.assertEqual(support.variant_key_problems({"fmb_results.json": data}, VARIANT), [])


if __name__ == "__main__":
    unittest.main()
