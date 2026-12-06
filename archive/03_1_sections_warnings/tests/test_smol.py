"""Offline tests for the smolagents agent (agent_smol). No network and no real model: the full-loop tests run the real
smolagents CodeAgent against a scripted fake House server inside this process.

Run in the agent image (smolagents is installed there), from the repo root:
  docker run --rm --network=none -v <repo>:/repo:ro -w /repo --entrypoint python t1-smol:dev -m unittest discover -s agent_smol/tests
Tests that need smolagents, pandas or a POSIX system skip themselves elsewhere.
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import pathlib
import sys
import tempfile
import threading
import time
import tomllib
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer

HERE = pathlib.Path(__file__).resolve().parents[1]
ROOT = next(p for p in HERE.parents if (p / "units").is_dir())
sys.path.insert(0, str(HERE))
import support  # noqa: E402
import tools  # noqa: E402

UNIT = ROOT / "units" / "t1-zero-coupon-bootstrapping"  # its instruction.md carries a canary
CANARY = tomllib.loads((UNIT / "card.toml").read_text(encoding="utf-8"))["contamination"]["canary_guid"].lower()

try:
    import smolagents  # noqa: F401
    HAVE_SMOL = True
except ImportError:
    HAVE_SMOL = False


def tmp() -> pathlib.Path:
    return pathlib.Path(tempfile.mkdtemp())


class TestSupport(unittest.TestCase):
    def test_scrub_and_sweep_remove_the_canary(self) -> None:
        support.CANARY_GUIDS.clear()
        support.load_canary(UNIT)
        text = support.scrub((UNIT / "instruction.md").read_text(encoding="utf-8"))
        self.assertNotIn(CANARY, text.lower())
        out = tmp()
        (out / "a.json").write_text(json.dumps({"id": CANARY.upper(), "v": 1}), encoding="utf-8")
        (out / "clean.txt").write_text("nothing", encoding="utf-8")
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(support.sweep_output(out), 1)
        self.assertNotIn(CANARY.encode(), (out / "a.json").read_bytes().lower())
        self.assertEqual(json.loads((out / "a.json").read_text(encoding="utf-8"))["v"], 1)

    def test_input_description_flags_pandas_name_clashes(self) -> None:
        task = tmp()
        (task / "instruction.md").write_text("x", encoding="utf-8")
        (task / "o.csv").write_text("option_id,S,K,T\nopt-1,100,90,0.5\n", encoding="utf-8")
        (task / "card.toml").write_text("[contamination]\ncanary_guid = 'x'\n", encoding="utf-8")
        text = support.describe_inputs(task)
        self.assertIn("column(s) T collide with pandas attributes", text)
        self.assertNotIn("card.toml", text)

    def test_skills_come_in_two_levels_and_can_be_switched(self) -> None:
        os.environ.pop("AGENT_SKILLS", None)
        always_text, always, cards, bodies = support.load_skills()
        self.assertEqual(sorted(always), ["numerical-verification", "spec-compliance"])
        self.assertIn("### Method choice", always_text)
        names = [n for n, _ in cards]
        self.assertEqual(sorted(names), sorted(bodies))
        self.assertIn("risk-measurement", names)
        for name, desc in cards:  # a card says what the skill covers and when to use it, in one line
            self.assertIn("Use when", desc, name)
            self.assertLess(len(desc), 400, name)
        self.assertIn("# Risk workflow", bodies["risk-measurement"])
        os.environ["AGENT_SKILLS"] = "none"
        try:
            self.assertEqual(support.load_skills(), ("", [], [], {}))
            os.environ["AGENT_SKILLS"] = "risk-measurement+spec-compliance"  # experiments: exactly these, in full
            text, used, cards, bodies = support.load_skills()
            self.assertEqual((sorted(used), cards, bodies), (["risk-measurement", "spec-compliance"], [], {}))
        finally:
            os.environ.pop("AGENT_SKILLS")


class TestTools(unittest.TestCase):
    def setUp(self) -> None:
        self.work = tmp()
        self.fns = tools.make_tools(UNIT, self.work, timeout_seconds=10)

    def test_a_script_cannot_take_a_module_name(self) -> None:
        guarded_open = self.fns["open"]
        with self.assertRaises(ValueError) as caught:
            guarded_open(self.work / "inspect.py", "w")  # the name that broke numpy in a real run
        self.assertIn("inspect_task.py", str(caught.exception))
        with guarded_open(self.work / "inspect_data.py", "w") as fh:  # ordinary names are fine
            fh.write("print('ok')\n")
        self.assertEqual(self.fns["run_file"]("inspect_data.py").split("\n[exit ")[0], "ok")
        (self.work / "random.py").write_text("x = 1\n", encoding="utf-8")  # written past open(), as pathlib does
        with self.assertRaises(ValueError) as caught:
            self.fns["run_file"]("inspect_data.py")
        self.assertIn("os.rename('random.py', 'random_task.py')", str(caught.exception))
        (self.work / "random.py").rename(self.work / "random_task.py")
        self.assertEqual(self.fns["run_file"]("inspect_data.py").split("\n[exit ")[0], "ok")

    def test_environment_note_lists_versions_and_says_not_to_check(self) -> None:
        note = support.environment_note()
        if not note:
            self.skipTest("numpy, pandas and scipy are in the agent image")
        self.assertIn("numpy ", note)
        self.assertIn("do not spend a request checking them", note)

    def test_a_huge_log_is_capped(self) -> None:
        import tools

        text = tools.save_log(self.work / "logs" / "big.log", b"a" * 3_000_000 + b"END")
        self.assertLess((self.work / "logs" / "big.log").stat().st_size, 1_100_000)
        self.assertTrue(text.endswith("END"))

    def test_run_file_keeps_a_log_and_reports_exit_and_time(self) -> None:
        (self.work / "talk.py").write_text("for i in range(3000):\n    print('line', i)\n", encoding="utf-8")
        out = self.fns["run_file"]("talk.py")
        self.assertRegex(out, r"\n\[exit 0, \d+\.\d s; full output: logs/run_1\.log\]$")
        log = (self.work / "logs" / "run_1.log").read_text(encoding="utf-8")
        self.assertIn("line 1500", log)  # the middle, cut from what the model sees, is in the log
        self.assertNotIn("line 1500\n", out)
        (self.work / "bad.py").write_text("raise SystemExit(3)\n", encoding="utf-8")
        with self.assertRaises(tools.ScriptFailed) as caught:
            self.fns["run_file"]("bad.py")
        self.assertIn("[exit 3, ", str(caught.exception))
        self.assertIn("logs/run_2.log", str(caught.exception))

    def test_edit_file_exact_loose_and_refusals(self) -> None:
        edit = self.fns["edit_file"]
        f = self.work / "s.py"
        f.write_text("x = 1\ny = x + 1   \nprint(\u201chi\u201d)\n", encoding="utf-8")
        self.assertEqual(edit("s.py", "x = 1", "x = 2"), "edited s.py: 1 replacement(s)")
        self.assertIn("x = 2", f.read_text(encoding="utf-8"))
        edit("s.py", "y = x + 1\nprint(\"hi\")", "y = x + 5\nprint(\"hi\")")  # trailing spaces and curly quotes
        self.assertIn("y = x + 5", f.read_text(encoding="utf-8"))
        with self.assertRaises(ValueError) as caught:
            edit("s.py", "z = 9", "z = 0")
        self.assertIn("could not find", str(caught.exception))
        f.write_text("a = 1\na = 1\n", encoding="utf-8")
        with self.assertRaises(ValueError) as caught:
            edit("s.py", "a = 1", "a = 2")
        self.assertIn("occurs 2 times", str(caught.exception))
        self.assertEqual(edit("s.py", "a = 1", "a = 2", replace_all=True), "edited s.py: 2 replacement(s)")
        with self.assertRaises(PermissionError):
            edit(UNIT / "card.toml", "a", "b")

    def test_edit_file_matches_a_block_by_its_first_and_last_lines(self) -> None:
        # The real case: the model's old text had one line the file no longer held.
        script = ("def attribution(x):\n"
                  "    spot_pnl_usd = spot_pnl_quote * quote_usd\n"
                  "    if pair in forward_points:\n"
                  "        fp_mid = forward_points[pair][tenor]['mid']\n"
                  "    else:\n"
                  "        fp_mid = (F_mid - S_curr) * pip_mult[pair]\n"
                  "    carry_pnl_quote = (fp_mid / pip_mult[pair]) * notional * sign\n"
                  "    carry_pnl_usd = carry_pnl_quote * quote_usd\n"
                  "    residual_pnl_usd = total_pnl_usd - spot_pnl_usd - carry_pnl_usd\n"
                  "    return residual_pnl_usd\n")
        (self.work / "solve.py").write_text(script, encoding="utf-8")
        old = ("    spot_pnl_usd = spot_pnl_quote * quote_usd\n"
               "    if pair in forward_points:\n"
               "        fp_mid = forward_points[pair][tenor]['mid']\n"
               "    else:\n"
               "        fp_mid = (F_mid - S_curr) * pip_mult[pair]\n"
               "    carry_pnl_quote = (fp_mid / pip_mult[pair]) * notional * sign\n"
               "    carry_pnl_usd = carry_pnl_quote * quote_usd\n"
               "    residual_pnl_quote = total_pnl_quote - spot_pnl_quote - carry_pnl_quote\n"
               "    residual_pnl_usd = total_pnl_usd - spot_pnl_usd - carry_pnl_usd")
        new = "    spot_pnl_usd = round(spot_pnl_quote * quote_usd, 2)\n    residual_pnl_usd = 0.0"
        result = self.fns["edit_file"]("solve.py", old, new)
        self.assertIn("lines 2-9 replaced, matched by their first and last lines", result)
        self.assertEqual((self.work / "solve.py").read_text(encoding="utf-8"),
                         "def attribution(x):\n" + new + "\n    return residual_pnl_usd\n")
        unrelated = "    totally_different = 1\n    nothing_alike = 2\n    still_nothing = 3"
        with self.assertRaises(ValueError) as caught:
            self.fns["edit_file"]("solve.py", unrelated, "x = 1")
        self.assertIn("could not find the old text", str(caught.exception))

    def test_a_failed_edit_shows_the_closest_region_with_line_numbers(self) -> None:
        (self.work / "s.py").write_text("a = 1\nb = 2\nspot_pnl_usd = spot * fx\nc = 3\nd = 4\n", encoding="utf-8")
        with self.assertRaises(ValueError) as caught:
            self.fns["edit_file"]("s.py", "spot_pnl_usd = spot * rate\nc = 3", "x")
        message = str(caught.exception)
        self.assertIn("closest region is lines 1-", message)
        self.assertIn("   3: spot_pnl_usd = spot * fx", message)

    def test_library_frames_are_collapsed_and_own_frames_kept(self) -> None:
        tb = "\n".join([
            "rows 3",
            "Traceback (most recent call last):",
            '  File "/lib/pandas/core/indexes/base.py", line 3641, in get_loc',
            "    return self._engine.get_loc(casted_key)",
            '  File "pandas/_libs/index.pyx", line 168, in get_loc',
            '  File "pandas/_libs/index.pyx", line 197, in get_loc',
            "KeyError: 'missing_col'",
            "",
            "The above exception was the direct cause of the following exception:",
            "",
            "Traceback (most recent call last):",
            '  File "/work/solve.py", line 5, in <module>',
            "    pick(df)",
            '  File "/work/solve.py", line 4, in pick',
            '    return frame["missing_col"]',
            "           ~~~~~^^^^^^^^^^^^^^^",
            '  File "/lib/pandas/core/frame.py", line 4378, in __getitem__',
            "    indexer = self.columns.get_loc(key)",
            '  File "/lib/pandas/core/indexes/base.py", line 3648, in get_loc',
            "    raise KeyError(key) from err",
            "KeyError: 'missing_col'",
        ])
        out = tools.condense_traceback(tb, ("/work",))
        self.assertIn("rows 3", out)  # printed output passes through
        self.assertIn('File "/work/solve.py", line 4, in pick', out)
        self.assertIn('    return frame["missing_col"]', out)
        self.assertIn("[... 2 library frames ...]", out)
        self.assertIn("[... 1 library frame ...]", out)
        self.assertIn("raise KeyError(key) from err", out)  # the frame that raised stays
        self.assertNotIn("frame.py", out)
        self.assertEqual(out.count("KeyError: 'missing_col'"), 2)
        self.assertEqual(tools.condense_traceback("plain output\nno frames", ("/work",)), "plain output\nno frames")

    def test_open_refuses_the_graders_files_only(self) -> None:
        guarded_open = self.fns["open"]
        for path in (UNIT / "card.toml", UNIT / "manifest.json", UNIT / "checks" / "test_outputs.py"):
            with self.assertRaises(PermissionError):
                guarded_open(path)
        with guarded_open(UNIT / "instruction.md", encoding="utf-8") as fh:
            self.assertTrue(fh.read(10))
        with guarded_open(self.work / "x.txt", "w") as fh:
            fh.write("ok")
        self.assertEqual((self.work / "x.txt").read_text(), "ok")

    def test_run_file_returns_output_and_raises_with_the_full_traceback(self) -> None:
        run_file = self.fns["run_file"]
        (self.work / "ok.py").write_text("import json\nprint('rows', 3)\n", encoding="utf-8")
        self.assertEqual(run_file("ok.py").split("\n[exit ")[0], "rows 3")
        (self.work / "bad.py").write_text("def inner(v):\n    return v['missing_key']\n\ninner({})\n", encoding="utf-8")
        with self.assertRaises(tools.ScriptFailed) as caught:
            run_file("bad.py")
        message = str(caught.exception)
        self.assertIn("KeyError: 'missing_key'", message)
        self.assertIn("line 2, in inner", message)  # the line inside the function, which smolagents' interpreter hides
        self.assertIn("return v['missing_key']", message)  # with its source
        with self.assertRaises(FileNotFoundError):
            run_file("nope.py")

    @unittest.skipUnless(HAVE_SMOL, "needs numpy and scipy (present in the agent image)")
    def test_a_script_can_import_the_helpers(self) -> None:
        fns = tools.make_tools(UNIT, self.work, timeout_seconds=30, import_paths=(str(HERE),))
        (self.work / "use_helpers.py").write_text(
            "from helpers.options import bs_price\nprint(round(float(bs_price(42, 40, 0.5, 0.1, 0.2)), 2))\n", encoding="utf-8")
        self.assertEqual(fns["run_file"]("use_helpers.py").split("\n[exit ")[0], "4.76")

    @unittest.skipUnless(os.name == "posix", "process groups need a POSIX system")
    def test_a_slow_script_is_stopped_with_everything_it_started(self) -> None:
        late = self.work / "late.txt"
        (self.work / "slow.py").write_text(
            "import subprocess, time\n"
            f"subprocess.Popen(['sh', '-c', 'sleep 14; echo late > {late}'])\n"
            "time.sleep(60)\n", encoding="utf-8")
        started = time.monotonic()
        with self.assertRaises(TimeoutError):
            self.fns["run_file"]("slow.py", timeout=5)
        self.assertLess(time.monotonic() - started, 20)
        time.sleep(11)
        self.assertFalse(late.exists())


SOLVE_CODE = '''import numpy as np
import pandas as pd
df = pd.read_csv("{task}/prices.csv")
assert df["T"].notna().all()
out = pd.DataFrame({{"id": df["id"], "double": df["price"] * 2}})
out.to_csv("{out}/results.csv", index=False)
print(out.shape)
'''


def reply_write_and_run(task: pathlib.Path, out: pathlib.Path, close: str = "</code>") -> str:
    code = SOLVE_CODE.format(task=task.as_posix(), out=out.as_posix())
    return ("Thought: write solve.py and run it.\n<code>\n"
            f"open('solve.py', 'w').write({code!r})\nprint(run_file('solve.py'))\n" + close)


FAILING = "Thought: try.\n<code>\nopen('broken.py', 'w').write(\"def f(d):\\n    return d['nope']\\nf({})\\n\")\nprint(run_file('broken.py'))\n</code>"
FINISH = "Thought: done.\n<code>\nfinal_answer('done')\n</code>"
LOOP = "Thought: keep going.\n<code>\nprint('still working')\n</code>"


class FakeHouse:
    """A scripted OpenAI-compatible endpoint on localhost that records every request body."""

    def __init__(self, replies, refuse=None) -> None:
        self.replies, self.bodies, self.refused = replies, [], []
        house = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):  # noqa: N802
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if refuse is not None and refuse(body):  # a request refused before admission (HTTP 400)
                    house.refused.append(body)
                    data = json.dumps({"error": {"message": "unsupported parameter", "type": "invalid_request_error"}}).encode()
                    self.send_response(400)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                    return
                house.bodies.append(body)
                n = len(house.bodies)
                text = house.replies(n)
                text, reason = text if isinstance(text, tuple) else (text, "stop")  # (text, "length") = cut reply
                data = json.dumps({"id": "x", "object": "chat.completion", "created": 0, "model": body.get("model"),
                                   "choices": [{"index": 0, "message": {"role": "assistant", "content": text},
                                                "finish_reason": reason}],
                                   "usage": {"prompt_tokens": 10, "completion_tokens": 10, "total_tokens": 20}}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *a):
                pass

        self.server = HTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server.server_port}"

    def close(self) -> None:
        self.server.shutdown()


@unittest.skipUnless(HAVE_SMOL, "smolagents is installed in the agent image")
class TestFullLoop(unittest.TestCase):
    def setUp(self) -> None:
        import solve

        self.solve = solve
        self.task, self.out, self.work = tmp(), tmp(), tmp()
        (self.task / "instruction.md").write_text("Double each price and save results.csv.", encoding="utf-8")
        (self.task / "prices.csv").write_text("id,price,T\na,1.5,0.5\nb,2.0,1.0\n", encoding="utf-8")
        self.saved_cwd = os.getcwd()
        os.environ.update(MODEL_TOKEN="t", MODEL_NAME="m", AGENT_WORKDIR=str(self.work), AGENT_SKILLS="none",
                          AGENT_FINISH_GATE="off")  # most tests finish without checks; the gate has its own tests

    def tearDown(self) -> None:
        os.chdir(self.saved_cwd)
        for k in ("MODEL_ENDPOINT", "MODEL_TOKEN", "MODEL_NAME", "AGENT_WORKDIR", "AGENT_SKILLS", "AGENT_FINISH_GATE"):
            os.environ.pop(k, None)

    def run_agent(self, replies, refuse=None) -> FakeHouse:
        house = FakeHouse(replies, refuse)
        os.environ["MODEL_ENDPOINT"] = house.url
        try:
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(self.solve.main(["solve", "--task-dir", str(self.task), "--out", str(self.out)]), 0)
        finally:
            house.close()
        return house

    def test_write_run_and_finish_in_two_requests(self) -> None:
        house = self.run_agent(lambda n: reply_write_and_run(self.task, self.out) if n == 1 else FINISH)
        self.assertEqual(len(house.bodies), 2)
        self.assertEqual((self.out / "results.csv").read_text().splitlines()[1], "a,3.0")
        body = house.bodies[0]
        self.assertNotIn("stop", body)  # no stop sequences: vLLM matches them inside the thinking too
        self.assertEqual((body["max_tokens"], body["chat_template_kwargs"]), (4000, {"low_effort": True, "reasoning_budget": 1500}))
        self.assertNotIn("tools", body)
        system = body["messages"][0]["content"]
        system = system if isinstance(system, str) else "".join(p.get("text", "") for p in system)
        self.assertIn("print(run_file(\"solve.py\"))", system)
        self.assertIn("1. UNDERSTAND (call 1, MUST): load every matching skill and helper group, inspect the inputs",
                      system)

    def test_a_cut_closing_tag_still_runs(self) -> None:
        house = self.run_agent(lambda n: reply_write_and_run(self.task, self.out, close="</code") if n == 1 else FINISH)
        self.assertEqual(len(house.bodies), 2)
        self.assertTrue((self.out / "results.csv").exists())

    def test_a_failing_script_shows_the_inner_line_and_steps_left(self) -> None:
        house = self.run_agent(lambda n: [FAILING, reply_write_and_run(self.task, self.out), FINISH][min(n, 3) - 1])
        self.assertEqual(len(house.bodies), 3)
        second = json.dumps(house.bodies[1]["messages"][-1])
        self.assertIn("KeyError", second)
        self.assertIn("line 2, in f", second)
        self.assertIn("[requests left: ", second)
        self.assertIn("Reply: Thought (1 to 4 sentences), then one code block.", second)
        self.assertTrue((self.out / "results.csv").exists())

    def test_cards_up_front_and_full_text_loaded_in_call_1(self) -> None:
        os.environ["AGENT_SKILLS"] = "all"
        load = ("Thought: inspect and load.\n<code>\nprint('rows', 2)\nload_skill('risk-measurement')\n"
                "load_helpers('options')\nfrom helpers.options import bs_price\n"
                "print(round(float(bs_price(42, 40, 0.5, 0.1, 0.2)), 2))\n</code>")
        house = self.run_agent(lambda n: load if n == 1 else FINISH)
        system = json.dumps(house.bodies[0]["messages"][0])
        self.assertIn("## Skill cards", system)
        self.assertIn("- risk-measurement: ", system)
        self.assertIn("## Helper group cards", system)
        self.assertIn("- options: ", system)
        self.assertNotIn("bs_greeks(S, K, T, r, sigma", system)  # level 2 is not in the prompt
        self.assertNotIn("stationarity conditions", system)  # a line only the full skill has
        self.assertIn("## SKILL: spec-compliance", system)  # the general skills are always on, in full
        second = json.dumps(house.bodies[1]["messages"][-1])
        self.assertIn("4.76", second)
        self.assertIn("bs_greeks(S, K, T, r, sigma", second)  # loaded helper group, with its usage line
        self.assertIn("e.g. bs_greeks(", second)
        self.assertIn("# Risk workflow", second)  # loaded skill, in full past the 1,500-character cut
        self.assertIn("stationarity conditions", second)  # the last line of that skill
        self.assertGreater(len(second), 6000)
        os.environ["AGENT_HELPERS"] = "none"
        try:
            house = self.run_agent(lambda n: FINISH)
        finally:
            os.environ.pop("AGENT_HELPERS")
        self.assertNotIn("## Helper group cards", json.dumps(house.bodies[0]["messages"][0]))

    def test_unknown_names_and_the_load_budget_give_clear_errors(self) -> None:
        os.environ["AGENT_SKILLS"] = "all"
        greedy = ("Thought: load everything.\n<code>\nfor g in ['options', 'risk', 'fixed_income', 'realized_vol', "
                  "'performance', 'data', 'fx', 'regression', 'garch', 'processes', 'copula', 'sec']:\n"
                  "    load_helpers(g)\nfor s in ['derivatives-pricing', 'risk-measurement', 'backtesting', "
                  "'fixed-income', 'sec-filings']:\n    load_skill(s)\n</code>")
        unknown = "Thought: load.\n<code>\nload_skill('options-pricing')\n</code>"
        house = self.run_agent(lambda n: [greedy, unknown, FINISH][min(n, 3) - 1])
        second = json.dumps(house.bodies[1]["messages"][-1])
        self.assertIn("load budget used", second)
        self.assertIn("LOADED (full text", second)  # what fitted before the budget ran out still arrives
        third = json.dumps(house.bodies[2]["messages"][-1])
        self.assertIn("no skill 'options-pricing'", third)
        self.assertIn("risk-measurement", third)  # the error lists the valid names

    def test_a_session_error_names_the_failing_statement(self) -> None:
        def text(body):
            c = body["messages"][-1]["content"]
            return c if isinstance(c, str) else "".join(p.get("text", "") for p in c)

        in_function = "Thought: a.\n<code>\ndef f(d):\n    x = 1\n    return d['nope']\ny = f({})\n</code>"
        in_loop = ("Thought: b.\n<code>\nimport numpy as np\nrows = []\nfor k in range(3):\n    a = np.zeros(2)\n"
                   "    a[0] = [1, 2]\n    rows.append(a)\n</code>")
        define = "Thought: c.\n<code>\ndef helper(v):\n    total = 0\n    total += v / 0\n    return total\n</code>"
        call_later = "Thought: d.\n<code>\nprint('calling')\nresult = helper(3)\n</code>"
        caught_then_other = ("Thought: e.\n<code>\ntry:\n    raise ValueError('missing')\nexcept ValueError:\n    pass\n"
                             "z = undefined_thing + 1\n</code>")
        flow = ("Thought: f.\n<code>\ndef first_even(xs):\n    for x in xs:\n        if x % 2 == 0:\n"
                "            return x\n    return None\nfor i in range(5):\n    if i == 2:\n        break\n"
                "print('flow', first_even([1, 3, 4]), i)\n</code>")
        replies = [in_function, in_loop, define, call_later, caught_then_other, flow, FINISH]
        house = self.run_agent(lambda n: replies[min(n, len(replies)) - 1])
        obs = [text(b) for b in house.bodies]
        self.assertIn("It failed at line 3 of the code that defined it: return d['nope']", obs[1])
        self.assertIn("It failed at line 5 of the code that defined it: a[0] = [1, 2]", obs[2])  # inside the loop
        self.assertIn("It failed at line 3 of the code that defined it: total += v / 0", obs[4])  # defined a step earlier
        self.assertIn("undefined_thing", obs[5])
        self.assertNotIn("missing", obs[5].split("Code execution failed", 1)[-1].split("[requests left")[0].split("It failed")[-1])
        self.assertIn("It failed at line 5 of the code that defined it: z = undefined_thing + 1", obs[5])
        self.assertIn("flow 4 2", obs[6])  # return and break still work
        self.assertNotIn("It failed", obs[6])
        self.assertIn("run it with run_file", obs[1])

    def test_a_loaded_skill_names_its_helper_groups(self) -> None:
        os.environ["AGENT_SKILLS"] = "all"
        lib = self.solve.Library()
        lib.load_helpers("fx")
        lib.load_skill("fixed-income")
        text = lib.take()
        self.assertIn("HELPER GROUPS FOR THIS SKILL", text)
        self.assertIn("- fixed_income: Day counts", text)
        self.assertIn("- fx: Covered-interest-parity", text)
        self.assertIn("(already loaded)", text.split("- fx:")[1].split("\n")[0])
        links = self.solve.support.skill_helper_groups()
        for skill, groups in links.items():  # every named group exists
            self.assertTrue(set(groups) <= set(lib.helpers.GROUPS), (skill, groups))
        self.assertEqual(set(links), {"backtesting", "derivatives-pricing", "fixed-income", "risk-measurement",
                                      "sec-filings"})

    def test_the_loading_example_matches_what_the_loaders_return(self) -> None:
        os.environ["AGENT_SKILLS"] = "all"
        lib = self.solve.Library()
        lib.load_skill("risk-measurement"), lib.load_helpers("risk")
        self.assertIn('load_skill("risk-measurement");    load_helpers("risk")', lib.how_to_load())
        self.assertIn("Put the load calls first in the block", lib.how_to_load())

        delivered = lib.take()
        self.assertIn("historical_var(x, alpha, method, x_is)", delivered)
        self.assertIn("# Risk workflow", delivered)
        for skill, group in (("derivatives-pricing", "options"), ("fixed-income", "fixed_income"),
                             ("backtesting", "performance"), ("sec-filings", "sec")):
            self.assertIn(f'load_skill("{skill}")', self.solve.HOW_TO_LOAD)
            fresh = self.solve.Library()
            fresh.load_skill(skill), fresh.load_helpers(group)  # every example name exists

    def test_load_calls_after_a_failing_line_are_run_for_the_model(self) -> None:
        os.environ["AGENT_SKILLS"] = "all"
        late = ("Thought: inspect then load.\n<code>\nimport pandas as pd\ndf = pd.read_csv('/no/such/file.csv')\n"
                "load_skill('fixed-income')\nload_helpers('fx')\n</code>")
        house = self.run_agent(lambda n: [late, FINISH][min(n, 2) - 1])
        second = json.dumps(house.bodies[1]["messages"][-1])
        self.assertIn("the harness ran them for you: skill:fixed-income, helpers:fx", second)
        self.assertIn("SKILL fixed-income", second)  # the full text arrives as if the model had loaded it
        self.assertNotIn("No skill or helper group is loaded yet", second)

    def test_singular_loader_and_non_python_text_hint(self) -> None:
        os.environ["AGENT_SKILLS"] = "all"
        leaked = "Thought: x.\n<code>\nx = data[k]?? Let's compute properly.\n</code>"
        singular = "Thought: load.\n<code>\nload_helper('risk')\n</code>"
        house = self.run_agent(lambda n: [leaked, singular, FINISH][min(n, 3) - 1])
        self.assertIn("Python syntax error at line 1 of your code: x = data[k]?? Let", json.dumps(house.bodies[1]["messages"][-1]))
        self.assertIn("Never reply in JSON", json.dumps(house.bodies[0]["messages"][0]))
        third = json.dumps(house.bodies[2]["messages"][-1])
        self.assertIn("historical_var(x, alpha, method, x_is)", third)
        self.assertNotIn("Python syntax error", third)
        system = json.dumps(house.bodies[0]["messages"][0])
        self.assertIn("# Skills and helpers", system)
        self.assertIn("3. VERIFY: once the deliverables are saved, the VERIFY INSTRUCTIONS arrive", system)
        self.assertIn("Keep\\n  each reply under about 100 lines of code", system)
        self.assertIn("a complete, compact solution to most\\n  tasks is 30 to 80 lines", system)
        self.assertEqual(system.count("no comment blocks or banners"), 1)  # said once, in the compact-code rule
        self.assertIn("Call 1 writes no solution code", system)
        self.assertIn(f'pd.read_csv(\\"{(self.task / "prices.csv").as_posix()}\\")', system)  # a real input path
        self.assertIn(f"- {(self.task / 'prices.csv').as_posix()} (", json.dumps(house.bodies[0]["messages"][1]))
        self.assertIn("write solve.py section by section", system)
        self.assertNotIn("# Part 1:", system)
        self.assertIn("append only the code that computes and saves it", self.solve.PHASE_VERIFY["fail"])
        self.assertIn("a saved verify.py of under\\n   8,000 characters", system)
        self.assertIn("Keep verify.py under 8,000 characters", self.solve.VERIFY_INTRO)
        self.assertIn("check(kind, ok, what)", self.solve.PHASE_VERIFY["none"])
        self.assertIn("Work from first principles", system)
        self.assertIn("Resending a 200-line script costs about a minute", system)
        self.assertIn("# Reply format (every reply)", system)
        self.assertIn("# Done means", system)
        self.assertNotIn("Load nothing that does not fit", system)

    def test_the_session_can_read_versions_but_no_other_dunder(self) -> None:
        probe = ("Thought: v.\n<code>\nimport numpy as np\nprint('version', np.__version__)\n"
                 "print(np.__class__)\n</code>")
        house = self.run_agent(lambda n: probe if n == 1 else FINISH)
        second = json.dumps(house.bodies[1]["messages"][-1])
        self.assertIn("version 2.", second)  # __version__ is readable
        self.assertIn("Forbidden access to dunder attribute: __class__", second)  # everything else stays refused

    def test_the_load_reminder_repeats_until_something_is_loaded_at_most_three_times(self) -> None:
        os.environ["AGENT_SKILLS"] = "all"
        skip = "Thought: look.\n<code>\nprint('rows', 2)\n</code>"
        house = self.run_agent(lambda n: [skip, LOOP, LOOP, LOOP, FINISH][min(n, 5) - 1])
        shown = ["No skill or helper group is loaded yet" in json.dumps(b["messages"][-1]) for b in house.bodies[1:]]
        self.assertEqual(shown[:4], [True, True, True, False])  # after outputs 1, 2 and 3, then no more
        self.assertNotIn(True, shown[3:])
        load = "Thought: look and load.\n<code>\nprint('rows', 2)\nload_helpers('risk')\n</code>"
        house = self.run_agent(lambda n: load if n == 1 else FINISH)
        self.assertNotIn("No skill or helper group is loaded yet", json.dumps(house.bodies[1]["messages"][-1]))

    def test_the_harness_seed_is_sent_and_dropped_if_refused(self) -> None:
        os.environ["QFBENCH_SEED"] = "1234"
        try:
            house = self.run_agent(lambda n: reply_write_and_run(self.task, self.out) if n == 1 else FINISH)
            self.assertEqual([b.get("seed") for b in house.bodies], [1234, 1234])
            self.assertEqual(house.bodies[0]["temperature"], 1.0)
            # a route that refuses the field: one refused request, then the run goes on without a seed
            house = self.run_agent(lambda n: reply_write_and_run(self.task, self.out) if n == 1 else FINISH,
                                   refuse=lambda body: "seed" in body)
            self.assertEqual(len(house.refused), 1)
            self.assertEqual(len(house.bodies), 2)
            self.assertNotIn("seed", house.bodies[0])
            self.assertTrue((self.out / "results.csv").exists())
        finally:
            os.environ.pop("QFBENCH_SEED")
        house = self.run_agent(lambda n: FINISH)  # no seed set: none sent
        self.assertNotIn("seed", house.bodies[0])

    def test_a_reply_cut_at_the_token_limit_is_named_as_such(self) -> None:
        cut = ("Thought: write it all.\n<code>\nscript = '''\nimport numpy as np\nx = np.arange(3)\n", "length")
        house = self.run_agent(lambda n: [cut, LOOP, FINISH][min(n, 3) - 1])
        second = json.dumps(house.bodies[1]["messages"][-1])
        self.assertIn("cut at the 4,000-token output limit", second)
        self.assertIn("open(path, 'a')", second)
        self.assertIn("and run it; each next reply", second)  # each part runs on its own
        self.assertIn("[Warning: Your last reply was cut", second)
        self.assertIn("First act on the [Warning: ...] above, in this next reply. Then: [Phase:", second)
        os.environ["AGENT_SKILLS"] = "all"
        clean = ("Thought: load and look.\n<code>\n# results.csv: doubled prices\n# price column doubled\n"
                 "# one row per input row\nload_helpers('risk')\nprint('rows', 2)\n</code>")
        house = self.run_agent(lambda n: clean if n == 1 else FINISH)
        self.assertNotIn("[Warning", json.dumps(house.bodies[1]["messages"][-1]))  # no warning, no pointer
        self.assertIn("act on every warning in your next reply", json.dumps(house.bodies[0]["messages"][0]))
        third = json.dumps(house.bodies[2]["messages"][-1])
        self.assertNotIn("cut at the 4,000-token output limit", third)  # only after the reply that was cut

    def test_a_cut_reply_is_not_run(self) -> None:
        cut = ("Thought: write it all.\n<code>\nopen('half.py', 'w').write('x = 1')\nprint(undefined_name\n", "length")
        house = self.run_agent(lambda n: [cut, reply_write_and_run(self.task, self.out), FINISH][min(n, 3) - 1])
        second = json.dumps(house.bodies[1]["messages"])
        self.assertIn("none of its code was run", second)
        self.assertIn("cut at the 4,000-token output limit", second)
        self.assertFalse((self.work / "half.py").exists())  # the cut code never executed

    def test_final_answer_is_held_once_when_deliverables_fail(self) -> None:
        (self.task / "instruction.md").write_text("Save /app/output/results.json and /app/output/table.csv.",
                                                  encoding="utf-8")
        bad = ("Thought: save.\n<code>\nopen(" + repr(str(self.out / "results.json")) + ", 'w').write('{broken')\n"
               "final_answer('done')\n</code>")
        house = self.run_agent(lambda n: bad if n == 1 else FINISH)
        second = json.dumps(house.bodies[1]["messages"][-1])
        self.assertIn("Not finished", second)
        self.assertIn("table.csv is named in the task but not saved", second)
        self.assertIn("results.json does not open", second)
        self.assertEqual(len(house.bodies), 2)  # held once, then the second final_answer is accepted

    def test_empty_outputs_are_named_and_hold_the_finish(self) -> None:
        (self.task / "instruction.md").write_text("Save /app/output/results.json.", encoding="utf-8")
        saved = json.dumps({"cip": {}, "rates": {"EUR": 1.1, "JPY": None}, "n": 3, "violations": []})
        bad = ("Thought: save.\n<code>\nopen(" + repr(str(self.out / "results.json")) + ", 'w').write("
               + repr(saved) + ")\nfinal_answer('done')\n</code>")
        house = self.run_agent(lambda n: bad if n == 1 else FINISH)
        second = json.dumps(house.bodies[1]["messages"][-1])
        self.assertIn("results.json: key 'cip' is empty", second)
        self.assertIn("results.json: key 'rates.JPY' is empty", second)
        self.assertNotIn("violations", second)  # an empty list can be a legitimate answer
        self.assertNotIn("key 'n'", second)
        (self.out / "t.csv").write_text("a,b\n", encoding="utf-8")
        self.assertIn("t.csv has a header but no rows", self.solve.empty_outputs(self.out))

    def test_final_answer_passes_when_deliverables_are_fine(self) -> None:
        house = self.run_agent(lambda n: reply_write_and_run(self.task, self.out) if n == 1 else FINISH)
        self.assertEqual(len(house.bodies), 2)
        self.assertNotIn("Not finished", json.dumps(house.bodies[-1]["messages"]))

    def verify_reply(self, lines, name: str = "verify.py") -> str:
        return self.script_reply("".join(f"print({line!r})\n" for line in lines), name)

    def script_reply(self, code: str, name: str = "verify.py") -> str:
        return (f"Thought: run {name}.\n<code>\nopen({name!r}, 'w').write({code!r})\n"
                f"print(run_file({name!r}))\n</code>")

    def test_phases_build_verify_fix_and_finish(self) -> None:
        os.environ["AGENT_FINISH_GATE"] = "on"
        long_task = "Double each price and save /app/output/results.csv.\n" + "Detail line of the specification.\n" * 60
        (self.task / "instruction.md").write_text(long_task + "LAST LINE OF THE TASK", encoding="utf-8")
        with_reqs = ("Thought: inspect.\n<code>\n# R1 results.csv: price doubled, check 2x input\n"
                     "# R2 column order id,double\nprint('rows', 2)\nload_helpers('risk')\n</code>")
        rerun ="Thought: rerun.\n<code>\nprint(run_file('solve.py'))\n</code>"
        replies = [with_reqs, reply_write_and_run(self.task, self.out),
                   self.verify_reply(["PASS R2 columns", "FAIL R1 doubled: row b"]), rerun,
                   self.verify_reply(["PASS [definition] R1 doubled", "PASS [route] R1 by hand", "PASS [sanity] no NaN"]), FINISH]
        house = self.run_agent(lambda n: replies[min(n, len(replies)) - 1])
        self.assertEqual(len(house.bodies), 6)  # no hold: verify.py passed on the current outputs
        obs = [json.dumps(b["messages"][-1]) for b in house.bodies]
        self.assertIn("[Phase: BUILD]", obs[1])
        self.assertIn("[Phase: VERIFY] Save verify.py", obs[2])
        self.assertIn("first principles: check each core number against what it means", obs[2])
        self.assertIn("Do not type the checks into the session", obs[2])
        self.assertIn("time left: about", obs[2])
        self.assertIn("VERIFY INSTRUCTIONS", obs[2])
        self.assertIn("LAST LINE OF THE TASK", obs[2])  # the task again, past the 1,500-character cut
        self.assertIn("# R1 results.csv: price doubled, check 2x input", obs[2])  # the model's own requirements
        self.assertIn("HELPER GROUPS YOU LOADED", obs[2])  # the helpers chosen in call 1, for verify.py
        self.assertIn("normal_var_es(mu, sigma, alpha)", obs[2])
        self.assertIn("Retyping solve.py's formula is not a check", obs[2])
        self.assertNotIn("VERIFY INSTRUCTIONS", obs[3])  # once
        self.assertIn("FAIL R1 doubled: row b", obs[3])
        self.assertIn("fix solve.py with edit_file", obs[3])
        self.assertIn("The outputs changed after the last verify.py run", obs[4])
        self.assertIn("[Phase: VERIFY] verify.py passed 3 checks. Now review the checks themselves", obs[5])
        self.assertIn("REVIEW YOUR CHECKS", obs[5])
        self.assertIn("PASS [route] R1 by hand", obs[5].split("YOUR CHECKS (all lines")[1])  # the check lines, again
        self.assertIn("# R1 results.csv: price doubled", obs[5].split("YOUR CHECKS (all lines")[1])

    def test_the_finish_gate_holds_until_verify_passes(self) -> None:
        os.environ["AGENT_FINISH_GATE"] = "on"
        house = self.run_agent(lambda n: reply_write_and_run(self.task, self.out) if n == 1 else FINISH)
        self.assertEqual(len(house.bodies), 3)  # held once (verify.py never ran), then accepted
        self.assertIn("VERIFY INSTRUCTIONS", json.dumps(house.bodies[1]["messages"][-1]))  # VERIFY after the save
        self.assertIn("verify.py has not been run", json.dumps(house.bodies[2]["messages"][-1]))
        failing = self.verify_reply(["FAIL ES >= VaR in row 3"])
        replies = [reply_write_and_run(self.task, self.out), failing, FINISH, FINISH]
        house = self.run_agent(lambda n: replies[min(n, len(replies)) - 1])
        self.assertEqual(len(house.bodies), 4)
        self.assertIn("verify.py reported FAIL lines", json.dumps(house.bodies[3]["messages"][-1]))
        house = self.run_agent(lambda n: LOOP if n < 21 else FINISH)  # finishing with 3 requests left
        self.assertEqual(len(house.bodies), 21)  # too few requests left to hold

    def test_a_json_style_reply_is_run_and_a_reply_without_code_is_named(self) -> None:
        as_json = json.dumps({"Thought": "Save it.", "code": "print('from json', 6 * 7)"})
        escaped_twice = '{"Thought": "x", "code": "a = 2\\\\nprint(\'twice\', a + 1)"}'
        prose = "Thought: I will now finish the task without code."
        house = self.run_agent(lambda n: [as_json, escaped_twice, prose, FINISH][min(n, 4) - 1])
        second = json.dumps(house.bodies[1]["messages"][-1])
        self.assertIn("from json 42", second)
        self.assertIn("Your reply was JSON", second)
        reply_turn = json.dumps(house.bodies[1]["messages"][-2])
        self.assertIn("```python", reply_turn)  # the history shows the right format
        self.assertNotIn("Calling tools", reply_turn)  # and no JSON-style tool-call record
        for body in house.bodies:
            self.assertNotIn("'function': {'name': 'python_interpreter'", json.dumps(body["messages"]))
        self.assertIn("twice 3", json.dumps(house.bodies[2]["messages"][-1]))
        fourth = json.dumps(house.bodies[3]["messages"][-1])
        self.assertIn("Your reply had no code. Every reply needs one code block", fourth)
        self.assertNotIn("regex pattern", fourth)  # smolagents' own wording is replaced
        bash = "Thought: list.\n```bash\nls /input\n```"
        tool = "Thought: run.\n<tool_call>\n<function=python>\n<parameter=code>\nprint(1)\n</parameter>\n</function>\n</tool_call>"
        no_code_json = '{"Thought": "done", "answer": "ok"}'
        house = self.run_agent(lambda n: [bash, tool, no_code_json, FINISH][min(n, 4) - 1])
        self.assertIn("Your code block is marked as bash; only Python blocks run", json.dumps(house.bodies[1]["messages"][-1]))
        self.assertIn("You wrote a tool call", json.dumps(house.bodies[2]["messages"][-1]))
        self.assertIn("You replied with a JSON object", json.dumps(house.bodies[3]["messages"][-1]))
        s = self.solve
        self.assertEqual(s.normalize_reply("Thought: a\n```python\nx = 1\n```"), ("Thought: a\n```python\nx = 1\n```", ""))
        self.assertEqual(s.normalize_reply("Thought: a\n<code>\nx = 1\n</code>"), ("Thought: a\n```python\nx = 1\n```", "tags"))
        self.assertEqual(s.normalize_reply("Thought: a\n```\nx = 1\n```")[1], "fence")
        self.assertEqual(s.normalize_reply("Thought: a\n```python3\nx = 1\n```")[1], "fence")
        self.assertEqual(s.normalize_reply("Thought: a\n```\nls -la /input && head x.csv\n```")[1], "")  # not Python: left alone
        self.assertEqual(s.normalize_reply('{"answer": 1}')[1], "")
        self.assertEqual(s.normalize_reply('final_answer("done")```'),
                         ('Thought:\n```python\nfinal_answer("done")\n```', "bare"))
        self.assertEqual(s.normalize_reply("Thought: done.\nprint(run_file('verify.py'))")[1], "bare")
        self.assertEqual(s.normalize_reply("Thought: I will finish the task now.")[1], "")

    def test_checks_written_in_the_session_count_as_verification(self) -> None:
        (self.task / "instruction.md").write_text("Double each price and save /app/output/results.csv.",
                                                  encoding="utf-8")
        body = "\n".join(f"v{i} = {i}" for i in range(41))
        checks = (f"Thought: check the outputs.\n```python\nimport pandas as pd\n{body}\n"
                  f"df = pd.read_csv({str(self.out / 'results.csv')!r})\nopen('check_log.txt', 'w').write('ok')\n"
                  "print('PASS results.csv has', len(df), 'rows')\nprint('PASS doubled values')\n```")
        house = self.run_agent(lambda n: [reply_write_and_run(self.task, self.out), checks, FINISH][min(n, 3) - 1])
        third = json.dumps(house.bodies[2]["messages"][-1])
        self.assertIn("saved as block_1.py and ran from there", third)
        self.assertIn("verify.py passed 2 checks but has no [definition] or [route] or [sanity] line", third)
        self.assertIn("Your checks ran from block_1.py, not verify.py: save them as verify.py", third)

    def test_an_invented_observation_and_what_follows_are_cut(self) -> None:
        invented = ("Thought: run.\n```python\nprint('real run')\n```\nObservation: real run\n"
                    "Thought: next.\n```python\nprint('invented second block')\n```")
        house = self.run_agent(lambda n: [invented, FINISH][min(n, 2) - 1])
        second = json.dumps(house.bodies[1]["messages"])
        self.assertIn("real run", second)
        self.assertNotIn("invented second block", second)  # neither run nor kept in the history
        self.assertEqual(self.solve.without_invented_turns("a\n```python\nx\n```"), ("a\n```python\nx\n```", False))
        in_string = 'Thought: t.\n```python\nnote = """\nObservation: kept\n"""\nprint(note)\n```'
        self.assertEqual(self.solve.without_invented_turns(in_string), (in_string, False))  # inside the code: kept

    def test_a_typed_in_answer_leaves_its_intent_but_not_its_numbers_in_the_history(self) -> None:
        dump = 'Thought: Give the final results.\n{"forward_rates": {"EUR/USD": {"1M": 1.0886}}, "net": 3}'
        house = self.run_agent(lambda n: [dump, LOOP, FINISH][min(n, 3) - 1])
        history = json.dumps(house.bodies[1]["messages"])
        self.assertIn("Give the final results.", history)  # what the model meant to do stays
        self.assertIn("I typed the results as JSON instead of computing them", history)  # and what it did
        self.assertNotIn("1.0886", history)  # but not the typed-in numbers it would copy
        self.assertIn("Every value must be computed by code from the inputs", history)

    def test_a_kept_shortcut_holds_the_finish_once_and_the_reasoning_switches(self) -> None:
        os.environ["AGENT_FINISH_GATE"] = "on"
        (self.task / "instruction.md").write_text("Save /app/output/results.json.", encoding="utf-8")
        target = str(self.out / "results.json")
        script = ("import json\nfrom scipy.integrate import quad\nfrom scipy import stats\n"
                  "v = quad(stats.norm.pdf, 1.0, 10)[0]\n"
                  f"json.dump({{'tail': v}}, open({target!r}, 'w'))\nprint('saved')\n")
        tagged = ["PASS [definition] a", "PASS [route] b", "PASS [sanity] c"]
        replies = [self.script_reply(script, "solve.py"), self.verify_reply(tagged),
                   "Thought: done.\n<code>\nprint('REVIEW OK')\nfinal_answer('done')\n</code>", FINISH, FINISH]
        house = self.run_agent(lambda n: replies[min(n, len(replies)) - 1])
        held = json.dumps(house.bodies[3]["messages"][-1])
        self.assertIn("saved by solve.py, which still holds a pattern flagged earlier", held)
        self.assertIn("integrates to a finite bound", held)
        self.assertEqual(len(house.bodies), 4)  # held once, then accepted
        self.assertEqual(house.bodies[0]["chat_template_kwargs"], {"low_effort": True, "reasoning_budget": 1500})
        self.assertEqual(house.bodies[0]["reasoning_budget"], 1500)  # the default cap
        os.environ.update(AGENT_REASONING_BUDGET="2000", AGENT_LOW_EFFORT="0")
        try:
            house = self.run_agent(lambda n: FINISH)
        finally:
            os.environ.pop("AGENT_REASONING_BUDGET"), os.environ.pop("AGENT_LOW_EFFORT")
        self.assertEqual(house.bodies[0]["chat_template_kwargs"], {"reasoning_budget": 2000})
        self.assertEqual(house.bodies[0]["reasoning_budget"], 2000)

    def test_a_hung_step_is_stopped_at_the_hard_cap(self) -> None:
        import subprocess

        hang = "Thought: wait.\n<code>\nimport time\ntime.sleep(120)\n</code>"
        house = FakeHouse(lambda n: hang)
        env = {**os.environ, "MODEL_ENDPOINT": house.url, "AGENT_HARD_CAP_SEC": "8", "PYTHONPATH": ""}
        started = time.monotonic()
        try:
            proc = subprocess.run([sys.executable, str(pathlib.Path(self.solve.__file__)), "solve", "--task-dir",
                                   str(self.task), "--out", str(self.out)], env=env, capture_output=True, text=True,
                                  timeout=90)
        finally:
            house.close()
        self.assertEqual(proc.returncode, 0)
        self.assertLess(time.monotonic() - started, 60)  # not the 120 s the step asked for
        self.assertIn("hard time cap (8 s) reached inside a step", proc.stderr)

    def test_saved_json_is_compared_with_the_tasks_example(self) -> None:
        task = ('Save results.\n```json\n{\n  "rates": {"<PAIR>": <float>},\n  "summary": {"n": ..., "best": "..."},\n'
                '  "rows": [...]\n}\n```\n')
        (self.out / "results.json").write_text(json.dumps(
            {"rates": {"EUR/USD": {"1M": 1.1}, "GBP/USD": 1.2}, "summary": {"n": 3}, "rows": [1]}), encoding="utf-8")
        found = self.solve.structure_problems(self.out, task)
        self.assertIn("results.json.rates.EUR/USD should be a single value (as in the task's example), not an object",
                      found)
        self.assertIn("results.json.summary: key 'best' from the task's example is missing", found)
        self.assertEqual(len(found), 2)  # GBP/USD and rows are fine
        (self.out / "other.json").write_text(json.dumps({"unrelated": 1}), encoding="utf-8")
        self.assertEqual(len(self.solve.structure_problems(self.out, task)), 2)  # a file the example does not describe

    def test_a_long_check_block_runs_as_a_script(self) -> None:
        body = "\n".join(f"v{i} = {i}" for i in range(45))
        checks = f"{body}\nprint('PASS [route] refit' if v1 == 1 else 'FAIL [route] refit')"
        self.assertTrue(self.solve.script_worthy(checks, ("results.json",)))

    def test_a_library_limit_gets_its_own_load_reminder(self) -> None:
        os.environ["AGENT_SKILLS"] = "all"
        skip = "Thought: look.\n<code>\nprint('rows', 2)\n</code>"
        (self.task / "instruction.md").write_text("Double each price.\n- Use only standard Python libraries: `json`.",
                                                  encoding="utf-8")
        house = self.run_agent(lambda n: [skip, FINISH][min(n, 2) - 1])
        second = json.dumps(house.bodies[1]["messages"][-1])
        self.assertIn("The task's library limit applies to solve.py only", second)
        self.assertEqual(second.count("No skill or helper group is loaded yet"), 1)  # one note, not two
        (self.task / "instruction.md").write_text("Double each price.", encoding="utf-8")
        house = self.run_agent(lambda n: [skip, FINISH][min(n, 2) - 1])
        self.assertNotIn("library limit", json.dumps(house.bodies[1]["messages"][-1]))
        self.assertIn('applies to solve.py only: still load the matching skill',
                      json.dumps(house.bodies[0]["messages"][0]))
        for text in ("Use only the Python standard library.", "No third-party packages."):
            self.assertTrue(self.solve.LIBRARY_LIMIT.search(text), text)
        self.assertFalse(self.solve.LIBRARY_LIMIT.search("Use numpy and scipy only for the grid."))

    def test_a_missing_check_kind_is_asked_for_twice_then_no_longer_holds(self) -> None:
        (self.task / "instruction.md").write_text("Double each price and save /app/output/results.csv.",
                                                  encoding="utf-8")
        partial = self.verify_reply(["PASS [definition] doubled", "PASS [route] by hand"])
        replies = [reply_write_and_run(self.task, self.out), partial, partial, partial, FINISH]
        house = self.run_agent(lambda n: replies[min(n, len(replies)) - 1])
        third = json.dumps(house.bodies[2]["messages"][-1])
        self.assertIn("has no [sanity] line", third)
        self.assertIn("[sanity] no NaN, infinity or placeholder", third)  # a concrete example line
        self.assertIn("('PASS' if <test> else 'FAIL')", third)  # computed, never a literal PASS
        self.assertIn("has no [sanity] line", json.dumps(house.bodies[3]["messages"][-1]))  # asked twice
        fifth = json.dumps(house.bodies[4]["messages"][-1])
        self.assertNotIn("has no [sanity] line", fifth)  # then the run goes on to the review
        self.assertIn("REVIEW YOUR CHECKS", fifth)

    def test_a_resent_script_and_a_cut_reply_get_measured_notes(self) -> None:
        body = "\n".join(f"value_{i} = {i} * 2" for i in range(40))
        first = f"Thought: compute.\n<code>\n{body}\nprint('first', value_39)\n</code>"
        again = f"Thought: again.\n<code>\n{body}\nprint('again', value_39)\n</code>"
        cut = ("Thought: long.\n<code>\n" + "x = 1\n" * 300, "length")
        house = self.run_agent(lambda n: [first, again, cut, FINISH][min(n, 4) - 1])
        second = json.dumps(house.bodies[1]["messages"][-1])
        self.assertNotIn("resent", second)
        third = json.dumps(house.bodies[2]["messages"][-1])
        self.assertIn("This reply resent 40 lines of code you had already sent (98%", third)
        self.assertIn("Change saved code with edit_file", third)
        self.assertNotIn("The harness saved this code", third)  # a resend is run as sent, never saved for the model
        self.assertIn("again 78", third)
        self.assertFalse((self.work / "block_1.py").exists())
        parts = "\n".join(f"open('solve.py', 'a').write('v{i} = {i}\\n')" for i in range(35))
        self.assertEqual(self.solve.resent_share(f"```python\n{parts}\n```", set(parts.splitlines()))["file"],
                         "solve.py")
        fourth = json.dumps(house.bodies[3]["messages"][-1])
        self.assertIn("cut at the 4,000-token output limit after 1,8", fourth)  # its measured size
        self.assertNotIn("This reply resent", fourth)

    def test_a_block_is_kept_by_what_its_run_did(self) -> None:
        (self.task / "instruction.md").write_text("Save /app/output/results.csv.", encoding="utf-8")
        body = "\n".join(f"v{i} = {i}" for i in range(45))
        target = str(self.out / "results.csv")
        # a solution that also prints PASS/FAIL words: it changed the outputs, so it is solve.py (bug 1)
        solution = (f"Thought: s.\n<code>\n{body}\nout_path = {target!r}\nopen(out_path, 'w').write('a\\n1\\n')\n"
                    "print('PASS' if v1 else 'FAIL')\n</code>")
        # checks that read the outputs and write their own log: verify.py, never solve.py
        checks = (f"Thought: c.\n<code>\n{body.replace('v', 'c')}\nopen('check.log', 'w').write('x')\n"
                  f"print('PASS [sanity] rows' if open({target!r}).read() else 'FAIL [sanity] rows')\n</code>")
        house = self.run_agent(lambda n: [solution, checks, FINISH][min(n, 3) - 1])
        self.assertIn("saved as solve.py and ran from there", json.dumps(house.bodies[1]["messages"][-1]))
        self.assertIn("saved as verify.py and ran from there", json.dumps(house.bodies[2]["messages"][-1]))
        self.assertIn("results.csv", "".join(p.name for p in self.out.iterdir()))  # the deliverable is kept
        self.assertIn("open(out_path", (self.work / "solve.py").read_text(encoding="utf-8"))

    def test_the_review_line_comes_with_a_review_queued_by_the_finish_gate(self) -> None:
        os.environ["AGENT_FINISH_GATE"] = "on"
        (self.task / "instruction.md").write_text("Double each price and save /app/output/results.csv.",
                                                  encoding="utf-8")
        tagged = ["PASS [definition] doubled", "PASS [route] by hand", "PASS [sanity] finite"]
        verify_and_finish = self.verify_reply(tagged).replace("\n</code>", "\nfinal_answer('done')\n</code>")
        house = self.run_agent(lambda n: [reply_write_and_run(self.task, self.out), verify_and_finish,
                                          FINISH, FINISH][min(n, 4) - 1])
        third = json.dumps(house.bodies[2]["messages"][-1])
        self.assertIn("REVIEW YOUR CHECKS", third)
        self.assertIn("Now review the checks themselves", third)  # bug 3: not the FINISH line
        self.assertNotIn("[Phase: FINISH]", third)

    def test_missing_kind_notices_count_verify_runs_not_outputs(self) -> None:
        (self.task / "instruction.md").write_text("Double each price and save /app/output/results.csv.",
                                                  encoding="utf-8")
        partial = self.verify_reply(["PASS [definition] doubled", "PASS [route] by hand"])
        look = "Thought: look.\n<code>\nprint('thinking')\n</code>"
        replies = [reply_write_and_run(self.task, self.out), partial, look, look, look, FINISH]
        house = self.run_agent(lambda n: replies[min(n, len(replies)) - 1])
        for body in house.bodies[2:6]:  # one verify run: still asked for after outputs that did not rerun it
            self.assertIn("has no [sanity] line", json.dumps(body["messages"][-1]))  # bug 4

    def test_solve_py_printing_checks_never_counts_as_verification(self) -> None:
        (self.task / "instruction.md").write_text("Double each price and save /app/output/results.csv.",
                                                  encoding="utf-8")
        own_checks = self.verify_reply(["PASS [definition] a", "PASS [route] b", "PASS [sanity] c"], name="solve.py")
        house = self.run_agent(lambda n: [reply_write_and_run(self.task, self.out), own_checks, FINISH][min(n, 3) - 1])
        third = json.dumps(house.bodies[2]["messages"][-1])
        self.assertIn("[Phase: VERIFY] Save verify.py", third)  # still waiting for a separate verify.py
        self.assertNotIn("REVIEW YOUR CHECKS", third)

    def test_a_long_solution_block_runs_as_solve_py(self) -> None:
        (self.task / "instruction.md").write_text("Save /app/output/results.csv.", encoding="utf-8")
        body = "\n".join(f"v{i} = {i}" for i in range(45))
        block = f"Thought: all.\n<code>\n{body}\nopen({str(self.out / 'results.csv')!r}, 'w').write('a\\n1\\n')\n</code>"
        house = self.run_agent(lambda n: [block, FINISH][min(n, 2) - 1])
        self.assertIn("it was saved as solve.py and ran from there", json.dumps(house.bodies[1]["messages"][-1]))
        self.assertTrue((self.work / "solve.py").exists())

    def test_holds_share_one_cap(self) -> None:
        self.assertEqual(self.solve.MAX_HOLDS, 3)

    def test_list_placeholders_in_the_tasks_example_accept_lists(self) -> None:
        task = '```json\n{"weights": <list of floats>, "summary": {"n": <int>}}\n```'
        (self.out / "r.json").write_text(json.dumps({"weights": [0.5, 0.5], "summary": {"n": 2}}), encoding="utf-8")
        self.assertEqual(self.solve.structure_problems(self.out, task), [])

    def test_a_comment_citing_the_task_clears_a_shortcut_note(self) -> None:
        s = self.solve
        plain = "from scipy.integrate import quad\n# integrate the tail\nv = quad(f, 1, 10)[0]\n"
        self.assertIn("integrates to a finite bound", s.shortcut_notes(plain, "solve.py"))  # an ordinary comment
        cited = "from scipy.integrate import quad\nv = quad(f, 1, 10)[0]  # the task integrates up to 10\n"
        self.assertEqual(s.shortcut_notes(cited, "solve.py"), "")

    def test_a_resent_block_runs_as_sent_with_only_a_note(self) -> None:
        body = "\n".join(f"value_{i} = {i} * 2" for i in range(40))
        checks = f"Thought: check.\n<code>\n{body}\nprint('PASS [sanity] ok' if value_39 else 'FAIL [sanity] no')\n</code>"
        session = "Thought: s.\n<code>\nkept = 3\n</code>"
        uses = f"Thought: use.\n<code>\n{body}\nprint('total', value_39 + kept)\n</code>"
        house = self.run_agent(lambda n: [checks, checks, session, uses, uses, FINISH][min(n, 6) - 1])
        third = json.dumps(house.bodies[2]["messages"][-1])
        self.assertIn("so it was saved as verify.py", third)  # auto-scripting, as for any check block
        self.assertIn("This reply resent 41 lines", third)
        self.assertFalse((self.work / "solve.py").exists())  # a check block never lands in solve.py
        sixth = json.dumps(house.bodies[5]["messages"][-1])
        self.assertIn("Change saved code with edit_file", sixth)
        self.assertIn("total 81", sixth)  # it still ran, in the session

    def test_draws_inside_an_expression_get_a_note(self) -> None:
        s = self.solve
        bad = ("import numpy as np\nrng = np.random.RandomState(42)\nu = rng.rand(10)\n"
               "x = np.where(u < 0.05, rng.normal(0, 3, 10), rng.normal(0, 1, 10))\n")
        self.assertIn("line 4 draws random numbers inside an expression", s.shortcut_notes(bad, "solve.py"))
        good = ("import numpy as np\nrng = np.random.RandomState(42)\nu = rng.rand(10)\na = rng.normal(0, 1, 10)\n"
                "b = rng.normal(0, 3, 10)\nx = np.where(u < 0.95, a, b)\n")
        self.assertEqual(s.shortcut_notes(good, "solve.py"), "")

    def test_numerical_shortcuts_get_a_note(self) -> None:
        s = self.solve
        cumsum = "import numpy as np\ndx = 0.1\npdf = np.ones(5)\ncdf = np.cumsum(kde.evaluate(grid)) * dx\n"
        self.assertIn("line 4 builds a CDF as a cumulative sum", s.shortcut_notes(cumsum, "solve.py"))
        quad = "from scipy.integrate import quad\nes = quad(lambda x: x, 1.6, 10)[0]\nok = quad(f, a, np.inf)\n"
        self.assertIn("line 2 integrates to a finite bound", s.shortcut_notes(quad, "solve.py"))
        self.assertEqual(s.shortcut_notes("from scipy.integrate import quad\nquad(f, 0, 1)\nquad(f, -np.inf, x)\n"
                                          "y = np.cumsum(returns)\n", "solve.py"), "")  # fine: no note
        script = ("from scipy.integrate import quad\nfrom scipy import stats\n"
                  "print(round(quad(stats.norm.pdf, 1.0, 10)[0], 4))\n")
        house = self.run_agent(lambda n: [self.script_reply(script, "tail.py"), FINISH][min(n, 2) - 1])
        second = json.dumps(house.bodies[1]["messages"][-1])
        self.assertIn("0.1587", second)
        self.assertIn("tail.py line 3 integrates to a finite bound", second)

    def test_verify_scripts_are_recognised(self) -> None:
        s = self.solve
        self.assertTrue(s.is_verify_script("verify.py"))
        self.assertTrue(s.is_verify_script("verify_outputs.py"))
        self.assertFalse(s.is_verify_script("check_inputs.py"))  # an input check is not a verification
        self.assertFalse(s.is_verify_script("block_2.py"))
        self.assertFalse(s.is_verify_script("solve.py"))

    def test_a_fail_line_is_found_in_a_long_output_and_before_a_non_zero_exit(self) -> None:
        os.environ["AGENT_FINISH_GATE"] = "on"
        (self.task / "instruction.md").write_text("Double each price and save /app/output/results.csv.",
                                                  encoding="utf-8")
        long_code = ("print('PASS first')\nprint('x' * 8000)\nprint('FAIL hidden in the middle')\n"
                     "for i in range(60):\n    print('PASS', i)\n")
        exit_code = "import sys\nprint('PASS a')\nprint('FAIL b: wrong sign')\nsys.exit(1)\n"
        replies = [reply_write_and_run(self.task, self.out), self.script_reply(long_code),
                   self.script_reply(exit_code), FINISH, FINISH]
        house = self.run_agent(lambda n: replies[min(n, len(replies)) - 1])
        third = json.dumps(house.bodies[2]["messages"][-1])
        self.assertIn("verify.py reported", third)
        self.assertIn("FAIL hidden in the middle", third)
        fourth = json.dumps(house.bodies[3]["messages"][-1])
        self.assertIn("FAIL b: wrong sign", fourth)
        self.assertNotIn("stopped with an error", fourth.split("[Phase:")[-1])

    def test_verify_writing_into_the_output_folder_is_undone_and_does_not_loop(self) -> None:
        os.environ["AGENT_FINISH_GATE"] = "on"
        (self.task / "instruction.md").write_text("Double each price and save /app/output/results.csv.",
                                                  encoding="utf-8")
        writes = (f"open({str(self.out / 'verify_report.json')!r}, 'w').write('{{}}')\n"
                  "print('PASS [definition] R1 doubled')\nprint('PASS [route] R1 again')\nprint('PASS [sanity] x')\n")
        replies = [reply_write_and_run(self.task, self.out), self.script_reply(writes), FINISH]
        house = self.run_agent(lambda n: replies[min(n, len(replies)) - 1])
        self.assertEqual(len(house.bodies), 3)  # no hold: the verify run passed on the outputs as they stand
        third = json.dumps(house.bodies[2]["messages"][-1])
        self.assertIn("removed. verify.py only reads the outputs", third)
        self.assertIn("verify.py passed 3 checks. Now review the checks themselves", third)

    def test_the_checks_are_reviewed_once_before_finishing(self) -> None:
        os.environ["AGENT_FINISH_GATE"] = "on"
        (self.task / "instruction.md").write_text("Double each price and save /app/output/results.csv.",
                                                  encoding="utf-8")
        tagged = ["PASS [definition] doubled", "PASS [route] by hand", "PASS [sanity] finite"]
        verify_and_finish = self.verify_reply(tagged).replace("\n</code>", "\nfinal_answer('done')\n</code>")
        self.assertIn("final_answer('done')", verify_and_finish)
        rerun = self.verify_reply(tagged)
        replies = [reply_write_and_run(self.task, self.out), verify_and_finish, rerun, FINISH]
        house = self.run_agent(lambda n: replies[min(n, len(replies)) - 1])
        self.assertEqual(len(house.bodies), 4)  # held once for the review, then the rerun passed and it finished
        third = json.dumps(house.bodies[2]["messages"][-1])
        self.assertIn("the checks themselves have not been reviewed", third)
        self.assertIn("REVIEW YOUR CHECKS", third)
        fourth = json.dumps(house.bodies[3]["messages"][-1])
        self.assertIn("[Phase: FINISH] verify.py passed 3 checks", fourth)  # reviewed once: no second review
        self.assertNotIn("REVIEW YOUR CHECKS", fourth)
        self.assertFalse((self.out / "verify_report.json").exists())

    def test_an_input_check_script_does_not_start_verify(self) -> None:
        (self.task / "instruction.md").write_text("Double each price and save /app/output/results.csv.",
                                                  encoding="utf-8")
        replies = [self.verify_reply(["PASS inputs have 2 rows"], name="check_inputs.py"),
                   reply_write_and_run(self.task, self.out), FINISH]
        house = self.run_agent(lambda n: replies[min(n, len(replies)) - 1])
        second = json.dumps(house.bodies[1]["messages"][-1])
        self.assertIn("[Phase: BUILD]", second)
        self.assertNotIn("VERIFY INSTRUCTIONS", second)
        self.assertIn("VERIFY INSTRUCTIONS", json.dumps(house.bodies[2]["messages"][-1]))

    def test_requirement_reminder_and_smolagents_stock_text_removed(self) -> None:
        failing = "Thought: x.\n<code>\nprint('look')\nundefined_name + 1\n</code>"
        house = self.run_agent(lambda n: [failing, LOOP, FINISH][min(n, 3) - 1])
        second = json.dumps(house.bodies[1]["messages"][-1])
        self.assertIn("Also list the task's requirements as # comments", second)
        self.assertNotIn("Now let's retry", second)
        self.assertTrue(second.rstrip('"}]').endswith("then one code block.\\n") or
                        "then one code block." in second[-120:])  # our footer is the last text
        third = json.dumps(house.bodies[2]["messages"][-1])
        self.assertNotIn("Last output from code snippet:\\nNone", third)
        self.assertNotIn("Also list the task's requirements", third)  # once

    def test_a_long_self_contained_block_runs_as_a_script(self) -> None:
        body = "\n".join(f"v{i} = {i}" for i in range(45))
        long_block = (f"Thought: all at once.\n<code>\nimport math\n{body}\nopen('note.txt', 'w').write('x')\n"
                      "print('total', v44 + math.floor(1.5))\n</code>")
        other = body.replace("v", "w")  # a different block, not a resend
        broken = f"Thought: again.\n<code>\n{other}\nopen('note.txt', 'w').write('x')\nd = {{}}\nprint(d['missing'])\n</code>"
        uses_session = f"Thought: reuse.\n<code>\n{body}\nprint('kept', kept_from_before)\n</code>"
        house = self.run_agent(lambda n: [long_block, broken, "Thought: s.\n<code>\nkept_from_before = 7\n</code>",
                                          uses_session, FINISH][min(n, 5) - 1])
        second = json.dumps(house.bodies[1]["messages"][-1])
        self.assertIn("saved as block_1.py and ran from there", second)
        self.assertIn("total 45", second)
        self.assertTrue((self.work / "block_1.py").exists())
        third = json.dumps(house.bodies[2]["messages"][-1])
        self.assertIn("block_2.py", third)
        self.assertIn("KeyError", third)
        self.assertIn("line 48", third)  # a real traceback with the failing line
        fifth = json.dumps(house.bodies[4]["messages"][-1])
        self.assertIn("kept 7", fifth)  # a block that needs the session runs in the session
        self.assertNotIn("block_3.py", fifth)

    def test_only_a_block_that_saves_a_named_deliverable_is_auto_scripted(self) -> None:
        body = "\n".join(f"v{i} = {i}" for i in range(45))
        debug = f"import json\n{body}\njson.dump({{}}, open('/app/output/debug.json', 'w'))"
        final = f"import json\n{body}\njson.dump({{}}, open('/app/output/results.json', 'w'))"
        named = ("results.json",)
        self.assertFalse(self.solve.script_worthy(debug, named))  # a debug file is not the solution
        self.assertTrue(self.solve.script_worthy(final, named))
        self.assertTrue(self.solve.script_worthy(debug, ()))  # the task names no file: any write counts
        self.assertFalse(self.solve.script_worthy(f"{body}\nprint(v1)", ()))

    def test_a_long_block_that_only_computes_stays_in_the_session(self) -> None:
        body = "\n".join(f"v{i} = {i}" for i in range(45))
        setup = f"Thought: load.\n<code>\nrows = [1, 2, 3]\n{body}\nprint('loaded', len(rows))\n</code>"
        later = "Thought: use.\n<code>\nprint('rows again', sum(rows) + v44)\n</code>"
        other = body.replace("v", "u")  # a different block, not a resend
        saves = f"Thought: save.\n<code>\nscaled = [7]\n{other}\nopen('saved.txt', 'w').write('x')\nprint('saved')\n</code>"
        uses_saved = "Thought: use it.\n<code>\nprint(scaled)\n</code>"
        house = self.run_agent(lambda n: [setup, later, saves, uses_saved, FINISH][min(n, 5) - 1])
        second = json.dumps(house.bodies[1]["messages"][-1])
        self.assertNotIn("ran as the script", second)
        self.assertIn("rows again 50", json.dumps(house.bodies[2]["messages"][-1]))  # its variables were kept
        self.assertIn("saved as block_1.py and ran from there", json.dumps(house.bodies[3]["messages"][-1]))
        fifth = json.dumps(house.bodies[4]["messages"][-1])
        self.assertIn("`scaled` was set in block_1.py, which ran as a separate script", fifth)

    def test_script_worthiness_and_check_lines(self) -> None:
        s = self.solve
        self.assertEqual(s.free_names("import numpy as np\ndef f(x):\n    return np.sum(x)\ny = f([1])\nprint(y, len([]))"), set())
        self.assertEqual(s.free_names("print(df.shape)"), {"df"})
        self.assertEqual(s.free_names("try:\n    pass\nexcept ValueError as e:\n    print(e)\n[k for k in range(2)]"), set())
        self.assertEqual(s.free_names("load_skill('x')"), {"load_skill"})
        self.assertIsNone(s.free_names("x = ("))
        self.assertEqual(s.check_lines("Checks PASS/FAIL\nPASS a\nb: FAIL\nnothing\nFAILED c"),
                         (4, ["b: FAIL", "FAILED c"]))

    def test_the_request_cap_holds_when_the_model_never_finishes(self) -> None:
        house = self.run_agent(lambda n: LOOP)
        self.assertEqual(len(house.bodies), self.solve.MAX_REQUESTS)

    def test_missing_environment_makes_no_model_call(self) -> None:
        os.environ.pop("MODEL_TOKEN")
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(self.solve.main(["solve", "--task-dir", str(self.task), "--out", str(self.out)]), 0)
        self.assertEqual(list(self.out.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
