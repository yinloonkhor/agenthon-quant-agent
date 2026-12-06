"""5_1: the spec audit in support.output_problems (exact CSV headers, key templates, numbers saved as text, summary
placeholders against a saved CSV, clamp rules, header-only CSVs the task allows) and the one hold of final_answer."""
from __future__ import annotations

import json
import pathlib
import sys
import tempfile
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import support  # noqa: E402

try:
    import pandas  # noqa: F401

    HAVE_PANDAS = True
except ImportError:
    HAVE_PANDAS = False


def out_dir(files: dict[str, object]) -> pathlib.Path:
    out = pathlib.Path(tempfile.mkdtemp())
    for name, content in files.items():
        text = content if isinstance(content, str) else json.dumps(content)
        (out / name).write_text(text, encoding="utf-8")
    return out


PARITY = """## Input Files

- `/app/data/quotes.csv` with columns:

`expiry,strike,bid,ask`

## Output Files

### `/app/output/parity_audit.csv`

Write one row per pair, sorted by `expiry` and then `strike`; timestamps end in `Z`.

Header and column order must be exact:

`expiry_ts,strike,call_bid,call_ask,put_bid,put_ask,violation_amount`

Rules:

- `violation_amount = max(forward_bid - theo, theo - forward_ask, 0)`

### `/app/output/results.json`

```json
{"spot_price": <float>, "pair_count": <int>, "quote_ts": <string>}
```
"""

CLEAN_PARITY = ("expiry_ts,strike,call_bid,call_ask,put_bid,put_ask,violation_amount\n"
                "2025-03-21T16:00:00Z,100.000000,2.4,2.6,2.0,2.1,0.000000\n")


@unittest.skipUnless(HAVE_PANDAS, "pandas is installed in the agent image")
class TestHeaders(unittest.TestCase):
    def test_exact_header_order_is_compared(self) -> None:
        out = out_dir({"parity_audit.csv": CLEAN_PARITY.replace("call_bid,call_ask", "call_ask,call_bid"),
                       "results.json": {"spot_price": 100.0, "pair_count": 1, "quote_ts": "x"}})
        problems = support.output_problems(out, PARITY)
        found = [p for p in problems if "header differs" in p]
        self.assertEqual(len(found), 1)
        self.assertIn("column 3 is 'call_ask', the task's is 'call_bid'", found[0])
        self.assertTrue(support.holds_finish(found[0]))

    def test_renamed_columns_and_an_index_column(self) -> None:
        out = out_dir({"parity_audit.csv": CLEAN_PARITY.replace("call_bid,call_ask", "bid_call,ask_call")})
        found = support.header_problems(out, PARITY)
        self.assertEqual(len(found), 1)
        self.assertIn("'call_bid', 'call_ask' missing, 'bid_call', 'ask_call' not in the task's header", found[0])
        out = out_dir({"parity_audit.csv": "," + CLEAN_PARITY})
        self.assertIn("(an index column?)", support.header_problems(out, PARITY)[0])

    def test_the_right_header_and_an_input_header_are_not_reported(self) -> None:
        out = out_dir({"parity_audit.csv": CLEAN_PARITY,
                       "results.json": {"spot_price": 100.0, "pair_count": 1, "quote_ts": "x"}})
        self.assertEqual(support.output_problems(out, PARITY), [])
        self.assertNotIn("quotes.csv", support.csv_header_specs(PARITY))

    def test_other_header_forms(self) -> None:
        text = """## Output Files

Create `/app/output/panel.csv` with exactly these columns:

```text
date,ticker,
score
```

### 2. `/app/output/monthly.csv`

Write a CSV with exactly these columns in exactly this order:

- `date`
- `n_long`

### `curve.csv`

Columns (in this order): `pillar_date`, `time_years`

### `/app/output/stats.csv`

| Column | Description |
|--------|-------------|
| `copula` | name |
| `mean_loss` | mean |
"""
        specs = support.csv_header_specs(text)
        self.assertEqual(specs["panel.csv"], (["date", "ticker", "score"], "exact"))
        self.assertEqual(specs["monthly.csv"], (["date", "n_long"], "order"))
        self.assertEqual(specs["curve.csv"], (["pillar_date", "time_years"], "order"))
        self.assertEqual(specs["stats.csv"], (["copula", "mean_loss"], "subset"))
        out = out_dir({"panel.csv": "date,ticker,score,extra\nx,y,1,2\n", "monthly.csv": "date,n_long\nx,1\n",
                       "curve.csv": "pillar_date,time_years\nx,1\n", "stats.csv": "copula,extra\ng,1\n"})
        found = support.header_problems(out, text)
        self.assertEqual(len(found), 2)
        self.assertIn("panel.csv: header differs from the task's: column(s) none missing, 'extra' not in", found[0])
        self.assertIn("stats.csv: header lacks the task's column(s) 'mean_loss'", found[1])

    def test_a_listed_header_without_order_words_reports_only_missing_columns(self) -> None:
        text = "## Outputs\n\n### `/app/output/portfolio.csv`\n\nWrite a CSV with columns:\n\n`date,ret`\n"
        out = out_dir({"portfolio.csv": "ret,date,extra\n1,x,2\n"})
        self.assertEqual(support.header_problems(out, text), [])


@unittest.skipUnless(HAVE_PANDAS, "pandas is installed in the agent image")
class TestEmptyCsv(unittest.TestCase):
    def test_header_only_is_fine_where_the_task_allows_it(self) -> None:
        text = ("## Output Files\n\n### `/app/output/excluded_days.csv`\n\nWrite a CSV with column `date`.\n"
                "If there are no excluded days, write the file with header only and no data rows.\n\n"
                "### `/app/output/schedule.csv`\n\nOne row per bar.\n")
        out = out_dir({"excluded_days.csv": "date\n", "schedule.csv": "datetime,qty\n"})
        problems = support.output_problems(out, text)
        self.assertEqual(problems, ["schedule.csv has a header but no rows"])
        self.assertTrue(support.holds_finish(problems[0]))

    def test_an_empty_cell_rule_does_not_allow_an_empty_file(self) -> None:
        text = ("## Output Files\n\n### `/app/output/weights.csv`\n\n- `ret` may be empty only if the source value is "
                "missing\n")
        self.assertEqual(support.empty_allowed(text, ["weights.csv"]), set())


EVT = """## Output

Output two JSON files. In the confidence-level keys, drop the "0." so 0.99 becomes 99, 0.995 becomes 995, etc.

`/app/output/results.json` should have var_{level}_{method} and es_{level}_{method} for each level and each method
(historical, normal, evt, garch_evt). Also for each method: backtest_{method}_violations (int).
"""


def evt_results(levels=("99", "995"), methods=("historical", "normal", "evt", "garch_evt")) -> dict:
    data = {f"{kind}_{lv}_{m}": 0.01 for kind in ("var", "es") for lv in levels for m in methods}
    data.update({f"backtest_{m}_violations": 3 for m in ("historical", "normal", "evt", "garch_evt")})
    return data


@unittest.skipUnless(HAVE_PANDAS, "pandas is installed in the agent image")
class TestKeyTemplates(unittest.TestCase):
    def test_listed_values_are_read(self) -> None:
        templates = {t[0]: t[3] for t in support.key_templates(EVT)}
        self.assertEqual(templates["var_{level}_{method}"], {"method": ["historical", "normal", "evt", "garch_evt"]})
        self.assertNotIn("alpha_{n_k}", [t[0] for t in support.key_templates(r"$\alpha_{n_k}$ and \sum_{k} x")])

    def test_complete_keys_pass(self) -> None:
        self.assertEqual(support.output_problems(out_dir({"results.json": evt_results()}), EVT), [])

    def test_a_missing_method_is_named(self) -> None:
        problems = support.output_problems(out_dir({"results.json": evt_results(methods=("historical", "normal",
                                                                                         "evt"))}), EVT)
        self.assertIn("results.json: keys of the form var_{level}_{method} missing: 'var_99_garch_evt', "
                      "'var_995_garch_evt'", problems[0])
        self.assertTrue(all(support.holds_finish(p) for p in problems))

    def test_a_level_against_the_stated_form(self) -> None:
        problems = support.output_problems(out_dir({"results.json": evt_results(levels=("990", "995"))}), EVT)
        self.assertEqual(len(problems), 2)
        self.assertIn("key 'var_990_historical' writes the level as '990'", problems[0])
        self.assertTrue(support.holds_finish(problems[0]))

    def test_example_keys_missing_are_still_reported(self) -> None:  # the 4_1 check: a note, not a hold
        text = '### `/app/output/summary.json`\n\n```json\n{"a": <float>, "b": <float>}\n```\n'
        problems = support.output_problems(out_dir({"summary.json": {"a": 1.0}}), text)
        self.assertEqual(problems, ["summary.json: key(s) of the task's example missing: 'b'"])
        self.assertFalse(support.holds_finish(problems[0]))  # examples often show only some keys (test_smol)


@unittest.skipUnless(HAVE_PANDAS, "pandas is installed in the agent image")
class TestNumbersAsText(unittest.TestCase):
    def test_unquoted_and_quoted_number_placeholders(self) -> None:
        out = out_dir({"parity_audit.csv": CLEAN_PARITY,
                       "results.json": {"spot_price": "100.5", "pair_count": 1, "quote_ts": "2025"}})
        problems = support.output_problems(out, PARITY)
        self.assertEqual(problems, ["results.json.spot_price is text ('100.5') where the task's example has a number"])
        self.assertTrue(support.holds_finish(problems[0]))
        text = ('### `solution.json`\n\n```json\n{"intermediates": {"n": {"value": "<int>"}, '
                '"label": {"value": "<string>"}}}\n```\n')
        out = out_dir({"solution.json": {"intermediates": {"n": {"value": "2190"}, "label": {"value": "12"}}}})
        self.assertEqual(support.output_problems(out, text),
                         ["solution.json.intermediates.n.value is text ('2190') where the task's example has a number"])


CREDIT = """## Outputs

#### 1. `granularity_adjustment.csv`

| Column | Description |
|--------|-------------|
| `confidence_level` | 0.95 or 0.99 |
| `granularity_adjustment` | GA in USD |

#### 2. `summary.json`

```json
{"granularity_adjustment_99": <float>, "total": <float>}
```
"""


@unittest.skipUnless(HAVE_PANDAS, "pandas is installed in the agent image")
class TestPlaceholders(unittest.TestCase):
    CSV = "confidence_level,granularity_adjustment,total\n0.95,1693370.02,5\n0.99,463466.31,5\n"

    def test_zero_summary_value_against_the_csv_row(self) -> None:
        out = out_dir({"granularity_adjustment.csv": self.CSV,
                       "summary.json": {"granularity_adjustment_99": 0.0, "total": 5}})
        problems = support.output_problems(out, CREDIT)
        self.assertEqual(len(problems), 1)
        self.assertIn("summary.json: granularity_adjustment_99 is 0.0 but granularity_adjustment.csv has 463466 for "
                      "granularity_adjustment at confidence_level 0.99 (check: summary value differs from "
                      "granularity_adjustment.csv)", problems[0])
        self.assertTrue(support.holds_finish(problems[0]))

    def test_null_against_a_one_valued_column_and_no_finding_when_consistent(self) -> None:
        out = out_dir({"granularity_adjustment.csv": self.CSV,
                       "summary.json": {"granularity_adjustment_99": 463466.31, "total": None}})
        problems = [p for p in support.output_problems(out, CREDIT) if "check:" in p]
        self.assertEqual(len(problems), 1)
        self.assertIn("summary.json: total is null but granularity_adjustment.csv has 5 for total", problems[0])
        out = out_dir({"granularity_adjustment.csv": self.CSV.replace("463466.31", "0"),
                       "summary.json": {"granularity_adjustment_99": 0.0, "total": 5}})
        self.assertEqual(support.output_problems(out, CREDIT), [])


CRYPTO = """## Objective

- VaR at `var_confidence` level (loss convention: positive = loss).
  Negate each annual return and take the value at index ceil(q n) - 1;
  clamp to zero (no negative losses).
- CVaR (expected shortfall): mean of losses beyond VaR; report as a positive number.
- Fix the sign of PC1 so that its correlation with the level-0 feature (`weighted_ofi_0`) is non-negative.
- `max_drawdown_net` reported as a **non-negative number**.

## Output Files

### `results.json`

```json
{"mc": {"var_95": "<float>", "cvar_95": "<float>", "mean": "<float>"}, "max_drawdown_net": "<float>"}
```

### `features.csv`

Columns: `weighted_ofi_0, pc1`.
"""


@unittest.skipUnless(HAVE_PANDAS, "pandas is installed in the agent image")
class TestClamps(unittest.TestCase):
    def test_terms(self) -> None:
        self.assertEqual(support.clamp_terms(CRYPTO), [("var", "token"), ("cvar", "token"),
                                                       ("max_drawdown_net", "name")])
        self.assertEqual(support.clamp_terms(PARITY), [("violation_amount", "name")])

    def test_negative_clamped_values_are_named(self) -> None:
        out = out_dir({"results.json": {"mc": {"var_95": -0.05, "cvar_95": -0.04, "mean": -0.1},
                                        "max_drawdown_net": 0.2},
                       "features.csv": "weighted_ofi_0,pc1\n-1.0,0.5\n2.0,-0.3\n"})
        problems = support.output_problems(out, CRYPTO)
        self.assertEqual(len(problems), 2)
        self.assertIn("results.json: mc.var_95 is -0.05, negative, but the task clamps VAR at zero", problems[0])
        self.assertIn("results.json: mc.cvar_95 is -0.04, negative, but the task clamps CVAR at zero", problems[1])
        self.assertTrue(all(support.holds_finish(p) for p in problems))

    def test_csv_column_clamped_by_max(self) -> None:
        out = out_dir({"parity_audit.csv": CLEAN_PARITY.replace(",0.000000\n", ",-0.010000\n"),
                       "results.json": {"spot_price": 100.0, "pair_count": 1, "quote_ts": "x"}})
        problems = support.output_problems(out, PARITY)
        self.assertEqual(len(problems), 1)
        self.assertIn("parity_audit.csv: column violation_amount has 1 negative value(s)", problems[0])


class TestOrderAndCap(unittest.TestCase):
    def test_holding_findings_come_first_and_survive_the_cap(self) -> None:
        notes = [f"x{i}.json: a is null (fine only where the task asks for it)" for i in range(9)]
        mixed = notes + ["parity_audit.csv: header differs from the task's: column 1 is 'a', the task's is 'b'"]
        mixed.sort(key=lambda p: not support.holds_finish(p))
        self.assertTrue(mixed[0].startswith("parity_audit.csv: header differs"))
        self.assertFalse(support.holds_finish(notes[0]))


try:
    import test_smol

    HAVE_LOOP = test_smol.HAVE_OPENAI and test_smol.HAVE_STACK
except Exception:
    HAVE_LOOP = False


@unittest.skipUnless(HAVE_LOOP, "openai and pandas are installed in the agent image")
class TestFinishHeldOnce(unittest.TestCase):
    """The full loop (borrowed from test_smol.TestFullLoop): a spec finding holds the first final_answer once."""
    setUp = test_smol.TestFullLoop.setUp if HAVE_LOOP else None
    tearDown = test_smol.TestFullLoop.tearDown if HAVE_LOOP else None
    run_agent = test_smol.TestFullLoop.run_agent if HAVE_LOOP else None

    def test_wrong_header_holds_final_answer_once(self) -> None:
        (self.task / "instruction.md").write_text(
            "## Output Files\n\n### `/app/output/results.csv`\n\nHeader and column order must be exact:\n\n"
            "`id,doubled,price`\n", encoding="utf-8")
        code = (f"import pandas as pd\nf = pd.read_csv(r'{self.task.as_posix()}/prices.csv')\n"
                "f['doubled'] = f['price'] * 2\n"
                f"f[['id', 'price', 'doubled']].to_csv(r'{self.out.as_posix()}/results.csv', index=False)\n")
        write = [("write_file", {"path": "solve.py", "content": code, "run": True})]
        finish = test_smol.FINISH
        house = self.run_agent(lambda n: [write, finish, finish][min(n, 3) - 1])
        self.assertEqual(len(house.bodies), 3)
        held = test_smol.last(house.bodies[2])["content"]
        self.assertIn("Not finished: the saved outputs do not match what the task states:\n- results.csv: header "
                      "differs from the task's: column 2 is 'price', the task's is 'doubled'", held)
        self.assertEqual(house.log.count("tool final_answer - held"), 1)  # never more than once
        self.assertIn("[smol] tool final_answer - ok", house.log)


if __name__ == "__main__":
    unittest.main()
