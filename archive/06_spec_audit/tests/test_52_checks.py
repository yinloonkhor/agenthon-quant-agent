"""5_2: spec-audit checks added to support.output_problems: a date-only end bound applied as midnight on intraday
data, p-values (NaN, out of [0, 1], null where siblings have one), values the task states sum to 1, and summary
totals against a saved table (a check only, never a hold)."""
from __future__ import annotations

import json
import pathlib
import sys
import tempfile
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import support  # noqa: E402

try:
    import pandas  # noqa: F401

    HAVE_PANDAS = True
except ImportError:
    HAVE_PANDAS = False


def folder(files: dict[str, object]) -> pathlib.Path:
    root = pathlib.Path(tempfile.mkdtemp())
    for name, content in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content if isinstance(content, str) else json.dumps(content), encoding="utf-8")
    return root


CRYPTO = """## Input Files

- `/app/data/funding_rates.csv` with `funding_time` (Unix ms).
- `/app/data/params.json` with the date range.

## Steps

- Filter to date range `[analysis_start, analysis_end]` from `params.json`.

## Output Files

### `funding_clean.csv`

Columns: `datetime, funding_rate`.
"""
MS = {"2023-12-30T16:00": 1703952000000, "2023-12-31T00:00": 1703980800000, "2023-12-31T08:00": 1704009600001,
      "2023-12-31T16:00": 1704038400000, "2024-01-01T00:00": 1704067200000}


def crypto_task(end: str = "2023-12-31", instruction: str = CRYPTO) -> pathlib.Path:
    rows = "\n".join(f"BTCUSDT,{ms},0.0001" for ms in MS.values())
    return folder({"instruction.md": instruction,
                   "environment/data/params.json": {"analysis_start": "2023-12-30", "analysis_end": end},
                   "environment/data/funding_rates.csv": "symbol,funding_time,funding_rate\n" + rows + "\n"})


def clean_csv(stamps: list[str]) -> str:
    return "datetime,funding_rate\n" + "".join(f"{s}:00Z,0.0001\n" for s in stamps)


@unittest.skipUnless(HAVE_PANDAS, "pandas")
class DateBound(unittest.TestCase):
    def problems(self, stamps, task=None, instruction=CRYPTO):
        task = task or crypto_task()
        out = folder({"funding_clean.csv": clean_csv(stamps)})
        return support.output_problems(out, instruction, frozenset({"funding_rates.csv", "params.json"}), task)

    def test_end_at_midnight_is_flagged_and_holds(self):
        found = [p for p in self.problems(["2023-12-30T16:00", "2023-12-31T00:00"]) if "date-only" in p]
        self.assertEqual(len(found), 1, found)
        self.assertIn("rows on 2023-12-31 after 00:00 were dropped", found[0])
        self.assertTrue(support.holds_finish(found[0]))

    def test_whole_end_day_dropped_is_flagged(self):
        self.assertTrue(any("date-only" in p for p in self.problems(["2023-12-30T08:00", "2023-12-30T16:00"])))

    def test_whole_day_kept_is_fine(self):
        stamps = ["2023-12-30T16:00", "2023-12-31T00:00", "2023-12-31T08:00", "2023-12-31T16:00"]
        self.assertFalse(any("date-only" in p for p in self.problems(stamps)))

    def test_end_with_time_is_not_a_date_only_bound(self):
        task = crypto_task(end="2023-12-31T00:00:00")
        self.assertFalse(any("date-only" in p for p in self.problems(["2023-12-30T16:00", "2023-12-31T00:00"], task)))

    def test_exclusive_end_is_left_alone(self):
        text = CRYPTO.replace("from `params.json`.", "from `params.json` (end exclusive).")
        task = crypto_task(instruction=text)
        found = self.problems(["2023-12-30T16:00", "2023-12-31T00:00"], task, text)
        self.assertFalse(any("date-only" in p for p in found))

    def test_key_not_named_in_the_task_is_ignored(self):
        text = CRYPTO.replace("`[analysis_start, analysis_end]` from `params.json`", "the dates in the parameters")
        found = self.problems(["2023-12-30T16:00", "2023-12-31T00:00"], crypto_task(instruction=text), text)
        self.assertFalse(any("date-only" in p for p in found))

    def test_daily_output_is_not_checked(self):
        found = self.problems(["2023-12-30T00:00", "2023-12-31T00:00"])
        self.assertFalse(any("date-only" in p for p in found))

    def test_bound_written_in_the_text(self):
        text = CRYPTO.replace("from `params.json`", "(`analysis_end`: 2023-12-31)")
        self.assertEqual(support.end_bounds(text, None), ["2023-12-31"])
        self.assertEqual(support.end_bounds("Use data from 2022-01-01 through 2023-12-31.", None), ["2023-12-31"])
        self.assertEqual(support.end_bounds("Use data from 2022-01-01 to 2023-12-31 (end exclusive).", None), [])

    def test_task_dir_recorded_by_input_files(self):
        task = crypto_task()
        support.input_files(task)
        try:
            out = folder({"funding_clean.csv": clean_csv(["2023-12-30T16:00", "2023-12-31T00:00"])})
            found = support.output_problems(out, CRYPTO, frozenset({"funding_rates.csv", "params.json"}))
            self.assertTrue(any("date-only" in p for p in found))
        finally:
            support._TASK_DIR = None


@unittest.skipUnless(HAVE_PANDAS, "pandas")
class PValues(unittest.TestCase):
    TEXT = "## Output Files\n\n### `markov_test.csv`\n\nColumns: `rating`, `chi2_stat`, `p_value`.\n"

    def test_nan_in_one_row_of_a_csv_holds(self):
        out = folder({"markov_test.csv": "rating,chi2_stat,p_value\nAAA,0.0,\nAA,33.0,0.00001\nA,61.0,0.0\n"})
        found = [p for p in support.output_problems(out, self.TEXT) if "p-value" in p]
        self.assertEqual(len(found), 1, found)
        self.assertTrue(support.holds_finish(found[0]))

    def test_out_of_range(self):
        out = folder({"markov_test.csv": "rating,chi2_stat,p_value\nAAA,1.0,1.5\nAA,33.0,0.01\n",
                      "r.json": {"adf_test": {"statistic": -3.0, "p_value": -0.1}}})
        found = support.output_problems(out, self.TEXT)
        self.assertTrue(any("outside [0, 1]" in p and "markov_test.csv" in p for p in found), found)
        self.assertTrue(any("r.json: adf_test.p_value is -0.1" in p for p in found), found)

    def test_json_nan_and_null_sibling(self):
        out = folder({"r.json": '{"period1": {"mean": 1, "adf_p_value": 0.02}, '
                                '"period2": {"mean": 2, "adf_p_value": null}, "test": {"pvalue": NaN}}'})
        found = support.output_problems(out, "Save `r.json`.")
        self.assertTrue(any("period2.adf_p_value is null" in p for p in found), found)
        self.assertTrue(any("test.pvalue is NaN" in p for p in found), found)
        self.assertTrue(all(support.holds_finish(p) for p in found if "p-value" in p))

    def test_nan_allowed_by_the_task(self):
        out = folder({"markov_test.csv": "rating,chi2_stat,p_value\nAAA,0.0,\nAA,33.0,0.00001\n"})
        text = self.TEXT + "\nWhere the test cannot run, leave the p-value NaN.\n"
        self.assertFalse(any("p-value" in p for p in support.output_problems(out, text)))

    def test_valid_p_values_and_other_names(self):
        out = folder({"markov_test.csv": "rating,chi2_stat,p_value,top\nAAA,0.0,1.0,5\nAA,33.0,0.0,7\n",
                      "r.json": {"p_value": 0.5, "pnl": -4.0, "top_p": 0.3, "spread": 2.0}})
        self.assertEqual(support.output_problems(out, self.TEXT), [])


@unittest.skipUnless(HAVE_PANDAS, "pandas")
class SumsToOne(unittest.TestCase):
    TEXT = ("Hedge weights must sum to one and respect the per-instrument bounds.\n\n## Output Files\n\n"
            "- `hedge_t0.json`\n")

    def test_json_weights_off(self):
        out = folder({"hedge_t0.json": {"weights": {"a": 0.5, "b": 0.6}, "rehedged_weights": [0.2, 0.8]}})
        found = [p for p in support.output_problems(out, self.TEXT) if "sum to 1" in p]
        self.assertEqual(len(found), 1, found)
        self.assertIn("hedge_t0.json: weights sums to 1.1", found[0])
        self.assertTrue(support.holds_finish(found[0]))

    def test_rounded_values_within_their_rounding(self):
        out = folder({"hedge_t0.json": {"weights": {"a": 0.3333, "b": 0.3333, "c": 0.3333}}})
        self.assertEqual(support.output_problems(out, self.TEXT), [])

    def test_intermediate_or_input_statements_are_ignored(self):
        self.assertEqual(support.sum_terms("Inverse-volatility weights normalised to sum to 1, then scaled by "
                                           "the risk budget."), [])
        self.assertEqual(support.sum_terms("- `/app/weights.json` - portfolio weights keyed by ticker (sum to 1.0)."),
                         [])
        self.assertEqual(support.sum_terms("3. Renormalize each row to sum to 1.0"), [])

    def test_backticked_csv_column_per_group(self):
        text = "The `weight` column must sum to 1 on each date.\n\n## Output Files\n\n- `w.csv`\n"
        good = folder({"w.csv": "date,asset,weight\nd1,a,0.4\nd1,b,0.6\nd2,a,0.5\nd2,b,0.5\n"})
        self.assertEqual(support.output_problems(good, text), [])
        bad = folder({"w.csv": "date,asset,weight\nd1,a,0.4\nd1,b,0.6\nd2,a,0.5\nd2,b,0.7\n"})
        found = support.output_problems(bad, text)
        self.assertTrue(any("column weight sums to 1.2 for date d2" in p for p in found), found)


@unittest.skipUnless(HAVE_PANDAS, "pandas")
class Totals(unittest.TestCase):
    def test_total_differs_from_column_is_a_check_not_a_hold(self):
        out = folder({"summary.json": {"total_pnl": 150.0}, "trades.csv": "id,pnl\n1,100.0\n2,100.0\n"})
        found = [p for p in support.output_problems(out, "Save `summary.json` and `trades.csv`.") if "total" in p]
        self.assertEqual(len(found), 1, found)
        self.assertIn("check:", found[0])
        self.assertFalse(support.holds_finish(found[0]))

    def test_matching_rounded_total_and_ambiguous_tables(self):
        out = folder({"summary.json": {"total_pnl": 200.0, "total_cost": 3.0},
                      "trades.csv": "id,pnl,cost\n1,100.004,1\n2,99.996,1\n",
                      "other.csv": "id,cost\n1,5\n"})
        self.assertFalse(any("total" in p for p in support.output_problems(out, "Save the files.")))

    def test_row_total(self):
        out = folder({"summary.json": {"total_exposure": 10.0}, "table.csv": "item,q1,q2\nexposure,4,5\nother,1,1\n"})
        found = support.output_problems(out, "Save the files.")
        self.assertTrue(any("sum of row exposure in table.csv is 9" in p for p in found), found)


if __name__ == "__main__":
    unittest.main()
