"""5_6: parse_sec_date idempotent and loud, the Crank-Nicolson/PSOR pricer and exercise boundary, the true/false CSV
check, and the hold of a final_answer that comes right after the skill notes arrived late."""
from __future__ import annotations

import contextlib
import io
import os
import pathlib
import sys
import tempfile
import time
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import support  # noqa: E402

try:
    import numpy as np
    import pandas as pd
    import scipy  # noqa: F401

    HAVE_STACK = True
except ImportError:
    HAVE_STACK = False

try:
    import test_smol

    HAVE_LOOP = test_smol.HAVE_OPENAI and test_smol.HAVE_STACK
except Exception:
    HAVE_LOOP = False


@unittest.skipUnless(HAVE_STACK, "numpy, pandas and scipy are installed in the agent image")
class TestParseSecDate(unittest.TestCase):
    def setUp(self) -> None:
        from helpers.sec import parse_sec_date

        self.parse = parse_sec_date

    def quiet(self, values):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            result = self.parse(values)
        return result, buf.getvalue()

    def test_strings_parse_as_before(self) -> None:
        values = pd.Series(["31-DEC-2025", "30-sep-2024", ""])
        got, printed = self.quiet(values)
        expected = pd.to_datetime(values.str.strip().str.title(), format="%d-%b-%Y", errors="coerce")
        pd.testing.assert_series_equal(got, expected)
        self.assertEqual(printed, "")  # a blank becomes NaT without a note

    def test_a_second_parse_changes_nothing(self) -> None:
        once, _ = self.quiet(pd.Series(["31-DEC-2025", "30-SEP-2024"], index=[5, 7]))
        twice, printed = self.quiet(once)
        pd.testing.assert_series_equal(twice, once)
        self.assertEqual(twice.isna().sum(), 0)
        self.assertEqual(printed, "")
        objects, _ = self.quiet(pd.Series([pd.Timestamp("2025-12-31"), None], dtype=object))
        self.assertEqual(objects.iloc[0], pd.Timestamp("2025-12-31"))
        frame = pd.DataFrame({"d": ["31-DEC-2025"]})
        frame["d"], _ = self.quiet(frame["d"])
        frame["d"], _ = self.quiet(frame["d"])
        self.assertEqual(frame["d"].iloc[0], pd.Timestamp("2025-12-31"))

    def test_values_lost_to_nat_are_reported(self) -> None:
        got, printed = self.quiet(["31-DEC-2025", "2025-12-31", "junk"])
        self.assertEqual(int(got.isna().sum()), 2)
        self.assertIn("parse_sec_date: 2 of 3 values became NaT", printed)
        self.assertEqual(printed.count("\n"), 1)


@unittest.skipUnless(HAVE_STACK, "numpy, pandas and scipy are installed in the agent image")
class TestCrankNicolson(unittest.TestCase):
    ARGS = (100.0, 100.0, 1.0, 0.05, 0.3)

    def setUp(self) -> None:
        from helpers import options

        self.o = options

    def test_european_matches_black_scholes(self) -> None:
        for option in ("put", "call"):
            res = self.o.fd_crank_nicolson(*self.ARGS, option, False, 400, 200, 300.0)
            bs = float(self.o.bs_price(*self.ARGS, option))
            self.assertLess(abs(res["price"] - bs), 1e-3, option)
            greeks = self.o.bs_greeks(*self.ARGS, option)
            self.assertLess(abs(res["delta"] - greeks["delta"]), 1e-3)
            self.assertLess(abs(res["gamma"] - greeks["gamma"]), 1e-4)
            self.assertEqual(res["grid"].shape, (401, 201))  # rows = S nodes, columns = times
            np.testing.assert_allclose(res["grid"][:, -1], res["payoff"])
            self.assertEqual((res["S"][-1], res["t"][-1]), (300.0, 1.0))

    def test_american_bounds(self) -> None:
        put_a = self.o.fd_crank_nicolson(*self.ARGS, "put", True, 200, 200, 300.0)
        put_e = self.o.fd_crank_nicolson(*self.ARGS, "put", False, 200, 200, 300.0)
        self.assertGreater(put_a["price"], put_e["price"] + 0.3)
        self.assertTrue(np.all(put_a["grid"] >= put_a["payoff"][:, None] - 1e-12))
        call_a = self.o.fd_crank_nicolson(*self.ARGS, "call", True, 200, 200, 300.0)
        call_e = self.o.fd_crank_nicolson(*self.ARGS, "call", False, 200, 200, 300.0)
        self.assertLess(abs(call_a["price"] - call_e["price"]), 1e-6)  # no dividend: never exercised early
        baw = self.o.baw_american(*self.ARGS, "put")
        self.assertLess(abs(put_a["price"] - baw), 0.05)

    def test_cash_dividends(self) -> None:
        divs = [(0.25, 2.5), (0.75, 2.5)]
        res = {(opt, am, d): self.o.fd_crank_nicolson(*self.ARGS, opt, am, 300, 600, 300.0,
                                                      dividends=divs if d else None)["price"]
               for opt in ("put", "call") for am in (True, False) for d in (True, False)}
        self.assertGreater(res["put", False, True], res["put", False, False])
        self.assertLess(res["call", False, True], res["call", False, False])
        self.assertGreater(res["call", True, True], res["call", False, True] + 0.1)  # exercise before a dividend
        # values of the reference solution of t1-american-option-fd-new (same grid; puts agree to 1e-7)
        self.assertAlmostEqual(res["put", True, True], 12.02792769, places=6)
        self.assertAlmostEqual(res["put", False, True], 11.63450081, places=6)
        # escrowed-dividend Black-Scholes for the European put, as a rough check of the jump's sign
        pv = sum(2.5 * np.exp(-0.05 * t) for t, _ in divs)
        self.assertLess(abs(res["put", False, True] - float(self.o.bs_price(100 - pv, *self.ARGS[1:], "put"))), 0.3)

    def test_exercise_boundary_skips_out_of_the_money_nodes(self) -> None:
        res = self.o.fd_crank_nicolson(*self.ARGS, "put", True, 300, 600, 300.0, dividends=[(0.25, 2.5), (0.75, 2.5)])
        b = self.o.exercise_boundary(res)
        self.assertEqual(list(b.columns), ["t", "S_star"])
        self.assertEqual(len(b), 601)
        self.assertTrue((b["S_star"] < 100).all())  # never S_max, where V = payoff = 0
        self.assertEqual(b["S_star"].iloc[-1], 99.0)
        self.assertGreater(b["S_star"].iloc[-2], 70.0)
        self.assertGreater(b["S_star"].nunique(), 20)
        call = self.o.fd_crank_nicolson(*self.ARGS, "call", True, 200, 200, 300.0, dividends=[(0.5, 5.0)])
        cb = self.o.exercise_boundary(call)
        self.assertTrue(((cb["S_star"] > 100) | (cb["S_star"] == 0.0)).all())  # smallest S above K, or none

    def test_red_black_psor_matches_the_node_by_node_sweep(self) -> None:
        rng = np.random.default_rng(1)
        m = 40
        a, c = rng.uniform(0.0, 0.5, m), rng.uniform(0.0, 0.5, m)
        diag = 1.0 + a + c + rng.uniform(0.1, 0.5, m)
        rhs, g = rng.uniform(0, 2, m), rng.uniform(0, 3, m)
        x = np.maximum(np.zeros(m), g).tolist()
        for _ in range(10000):  # the textbook projected Gauss-Seidel/SOR sweep
            err = 0.0
            for j in range(m):
                s = rhs[j] + (a[j] * x[j - 1] if j else 0.0) + (c[j] * x[j + 1] if j < m - 1 else 0.0)
                y = max(g[j], x[j] + 1.3 * (s / diag[j] - x[j]))
                err += (y - x[j]) ** 2
                x[j] = y
            if err < 1e-24:
                break
        got, its = self.o._psor(rhs, a, diag, c, np.maximum(0.0, g), g, 1.3, 1e-12, 10000)
        self.assertGreater(its, 0)
        np.testing.assert_allclose(got, x, atol=1e-10)

    def test_a_200_by_200_american_grid_is_fast(self) -> None:
        start = time.perf_counter()
        self.o.fd_crank_nicolson(*self.ARGS, "put", True, 200, 200, 300.0, dividends=[(0.5, 2.0)])
        self.o.fd_crank_nicolson(*self.ARGS, "call", True, 200, 200, 300.0, dividends=[(0.5, 2.0)])
        self.assertLess(time.perf_counter() - start, 2.0)

    def test_listing_states_the_conventions(self) -> None:
        import helpers

        text = helpers.index("options")
        line = next(ln for ln in text.splitlines() if ln.strip().startswith("fd_crank_nicolson("))
        for part in ("rows = S nodes", "columns = times", "V(max(S - D, 0), t_d+)", "max with the payoff",
                     "Returns a dict with price"):
            self.assertIn(part, line)
        line = next(ln for ln in text.splitlines() if ln.strip().startswith("exercise_boundary("))
        self.assertIn("only where payoff > 0", line)
        self.assertIn("Returns a DataFrame with columns t and S_star", line)
        self.assertIn("Crank-Nicolson", helpers.cards())


TCA = """## Outputs

### `/app/output/fills.csv`

Header:

`bucket_index,fill_qty,is_empty_bucket`

Rules for row content:

- `is_empty_bucket` is `true` iff eligible trade count is zero, else `false`

### `/app/output/results.json`

```json
{"is_empty_bucket": {"value": <bool>}}
```
"""


def out_dir(files: dict[str, str]) -> pathlib.Path:
    out = pathlib.Path(tempfile.mkdtemp())
    for name, text in files.items():
        (out / name).write_text(text, encoding="utf-8")
    return out


@unittest.skipUnless(HAVE_STACK, "pandas is installed in the agent image")
class TestLowercaseBooleans(unittest.TestCase):
    MSG = "fills.csv: booleans are written True/False; the task shows true/false (column is_empty_bucket)"

    def problems(self, instruction: str, csv_text: str) -> list[str]:
        out = out_dir({"fills.csv": csv_text, "results.json": '{"is_empty_bucket": {"value": true}}'})
        return support.output_problems(out, instruction, frozenset(), task_dir=None)

    def test_python_booleans_hold_once(self) -> None:
        found = self.problems(TCA, "bucket_index,fill_qty,is_empty_bucket\n0,1.5,False\n1,,True\n")
        self.assertIn(self.MSG, found)
        self.assertTrue(support.holds_finish(self.MSG))

    def test_lowercase_text_passes(self) -> None:
        found = self.problems(TCA, "bucket_index,fill_qty,is_empty_bucket\n0,1.5,false\n1,,true\n")
        self.assertFalse([p for p in found if "booleans" in p])

    def test_no_lowercase_in_the_task_no_finding(self) -> None:
        for text in (TCA.replace("`true`", "True").replace("`false`", "False"),
                     TCA.replace("`true` iff", "`True` iff").replace("else `false`", "else `False`"),
                     TCA.replace("`is_empty_bucket` is", "the flag is")):
            found = self.problems(text, "bucket_index,fill_qty,is_empty_bucket\n0,1.5,False\n1,,True\n")
            self.assertFalse([p for p in found if "booleans" in p], text)

    def test_mixed_or_numeric_cells_are_not_flagged(self) -> None:
        found = self.problems(TCA, "bucket_index,fill_qty,is_empty_bucket\n0,1.5,0\n1,,1\n")
        self.assertFalse([p for p in found if "booleans" in p])

    def test_true_slash_false_and_csv_examples(self) -> None:
        cols = support.lowercase_bool_columns("- flagged: true/false, whether the bar is flagged\n")
        self.assertIn("flagged", cols)
        cols = support.lowercase_bool_columns("Example:\n```csv\ndate,breach\n2024-01-02,false\n```\n")
        self.assertEqual(cols & {"date", "breach"}, {"breach"})
        self.assertNotIn("x", support.lowercase_bool_columns("`x` is True if it holds (a JSON <bool>)\n"))


@unittest.skipUnless(HAVE_LOOP, "openai and pandas are installed in the agent image")
class TestLateSkillNotesHold(unittest.TestCase):
    """The full loop (test_smol.TestFullLoop): a final_answer right after the preloaded skill text arrived, with the
    outputs saved before it, is held once."""
    setUp = test_smol.TestFullLoop.setUp if HAVE_LOOP else None
    tearDown = test_smol.TestFullLoop.tearDown if HAVE_LOOP else None
    run_agent = test_smol.TestFullLoop.run_agent if HAVE_LOOP else None
    write_solve = test_smol.TestFullLoop.write_solve if HAVE_LOOP else None
    HELD = ("The skill notes above arrived after you wrote your outputs: check your code against them (units, "
            "scaling, the helper functions listed) and rerun, then finish.")
    LOGGED = "final_answer held: the skill text arrived"

    def skill(self, name: str = "skill:risk-measurement") -> None:
        os.environ["AGENT_SKILLS"] = "all"
        os.environ["AGENT_PRELOAD"] = name

    def test_finish_right_after_the_notes_is_held_once(self) -> None:
        self.skill()
        finish = test_smol.FINISH
        house = self.run_agent(lambda n: [self.write_solve(), finish, finish, finish][min(n, 4) - 1])
        self.assertIn("=== SKILL risk-measurement ===", test_smol.last(house.bodies[1])["content"])
        self.assertEqual(len(house.bodies), 3)
        self.assertIn(self.HELD, test_smol.last(house.bodies[2])["content"])
        self.assertEqual(house.log.count(self.LOGGED), 1)
        self.assertIn("[smol] tool final_answer - ok", house.log)

    def test_one_step_later_is_held_too(self) -> None:
        self.skill()
        look = [("python", {"code": "print(1)"})]
        house = self.run_agent(lambda n: [self.write_solve(), look, test_smol.FINISH,
                                          test_smol.FINISH][min(n, 4) - 1])
        self.assertEqual(len(house.bodies), 4)
        self.assertIn(self.HELD, test_smol.last(house.bodies[3])["content"])

    def test_no_hold_when_the_notes_came_before_the_outputs(self) -> None:
        self.skill()
        look = [("python", {"code": "print(1)"})]
        house = self.run_agent(lambda n: [look, self.write_solve(), test_smol.FINISH][min(n, 3) - 1])
        self.assertEqual(len(house.bodies), 3)
        self.assertNotIn(self.LOGGED, house.log)

    def test_no_hold_two_steps_after_or_for_helper_lists(self) -> None:
        self.skill()
        look = [("python", {"code": "print(1)"})]
        house = self.run_agent(lambda n: [self.write_solve(), look, look, test_smol.FINISH][min(n, 4) - 1])
        self.assertEqual(len(house.bodies), 4)
        self.assertNotIn(self.LOGGED, house.log)
        self.skill("helpers:risk")
        house = self.run_agent(lambda n: [self.write_solve(), test_smol.FINISH][min(n, 2) - 1])
        self.assertEqual(len(house.bodies), 2)

    def test_one_hold_carries_both_reasons(self) -> None:
        self.skill()
        (self.task / "instruction.md").write_text(
            "## Output Files\n\n### `/app/output/results.csv`\n\nHeader and column order must be exact:\n\n"
            "`double,id`\n", encoding="utf-8")
        finish = test_smol.FINISH
        house = self.run_agent(lambda n: [self.write_solve(), finish, finish][min(n, 3) - 1])
        self.assertEqual(len(house.bodies), 3)
        held = test_smol.last(house.bodies[2])["content"]
        self.assertIn("Not finished: the saved outputs do not match what the task states", held)
        self.assertIn(self.HELD, held)
        self.assertEqual(house.log.count("tool final_answer - held"), 1)
        self.assertIn("[smol] tool final_answer - ok", house.log)


if __name__ == "__main__":
    unittest.main()
