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

class TestTools(unittest.TestCase):
    def setUp(self) -> None:
        self.work = tmp()
        self.fns = tools.make_tools(UNIT, self.work, timeout_seconds=10)

    def test_an_existing_script_is_edited_not_rewritten(self) -> None:
        guarded_open = self.fns["open"]
        with guarded_open(self.work / "solve.py", "w") as fh:  # a new script can be written
            fh.write("x = 1\nprint(x)\n")
        with self.assertRaises(FileExistsError) as caught:  # writing over it is refused, and says what to do
            guarded_open(self.work / "solve.py", "w")
        self.assertIn('edit_file("solve.py"', str(caught.exception))
        self.assertIn("solve_2.py", str(caught.exception))
        self.assertEqual((self.work / "solve.py").read_text(encoding="utf-8"), "x = 1\nprint(x)\n")  # untouched
        with guarded_open(self.work / "solve.py", "a") as fh:  # a next section is appended
            fh.write("print(x + 1)\n")
        with guarded_open(self.work / "notes.txt", "w") as fh:  # only scripts are protected
            fh.write("a")
        with guarded_open(self.work / "notes.txt", "w") as fh:
            fh.write("b")
        self.assertEqual(self.fns["run_file"]("solve.py").split("\n[exit ")[0], "1\n2")

    def test_edit_file_checks_the_syntax_and_shows_the_edited_lines(self) -> None:
        edit = self.fns["edit_file"]
        body = "\n".join(f"a{i} = {i}" for i in range(40)) + "\nprint(a39)\n"
        (self.work / "solve.py").write_text(body, encoding="utf-8")
        result = edit("solve.py", "a20 = 20", "a20 = 200")
        self.assertIn("1 replacement(s)", result)
        self.assertIn("   21  a20 = 200", result)  # numbered, in place
        self.assertIn("    6  a5 = 5", result)  # 15 lines of context before
        self.assertNotIn("a0 = 0", result)  # but not the whole file
        with self.assertRaises(SyntaxError) as caught:
            edit("solve.py", "a21 = 21", "a21 = (21")
        self.assertIn("the file was not changed", str(caught.exception))
        self.assertIn("a21 = 21", (self.work / "solve.py").read_text(encoding="utf-8"))
        with self.assertRaises(ValueError) as caught:  # a miss names the closest region
            edit("solve.py", "a21 = 2l", "a21 = 3")
        self.assertIn("could not find the old text", str(caught.exception))
        (self.work / "notes.txt").write_text("not ( python", encoding="utf-8")  # only .py files are parsed
        self.assertIn("1 replacement(s)", edit("notes.txt", "not", "still not"))

    def test_a_file_that_is_already_broken_can_still_be_edited(self) -> None:
        edit = self.fns["edit_file"]
        (self.work / "solve.py").write_text("x = (1\ny = 2\nz = [3\n", encoding="utf-8")  # two syntax errors
        result = edit("solve.py", "y = 2", "y = 20")  # an edit elsewhere is not refused (two runs looped on that)
        self.assertIn("still has a syntax error", result)
        result = edit("solve.py", "x = (1", "x = (1)")
        self.assertIn("still has a syntax error", result)
        self.assertIn("line 3", result)
        result = edit("solve.py", "z = [3", "z = [3]")
        self.assertIn("parses again", result)
        with self.assertRaises(SyntaxError):  # once it parses, breaking it again is refused
            edit("solve.py", "y = 20", "y = (20")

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
        for k in ("MODEL_ENDPOINT", "MODEL_TOKEN", "MODEL_NAME", "AGENT_WORKDIR", "AGENT_SKILLS", "AGENT_FINISH_GATE",
                  "AGENT_RETRIEVE", "AGENT_PRELOAD"):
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

    def test_a_cut_closing_tag_still_runs(self) -> None:
        house = self.run_agent(lambda n: reply_write_and_run(self.task, self.out, close="</code") if n == 1 else FINISH)
        self.assertEqual(len(house.bodies), 2)
        self.assertTrue((self.out / "results.csv").exists())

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

    def test_final_answer_passes_when_deliverables_are_fine(self) -> None:
        house = self.run_agent(lambda n: reply_write_and_run(self.task, self.out) if n == 1 else FINISH)
        self.assertEqual(len(house.bodies), 2)
        self.assertNotIn("Not finished", json.dumps(house.bodies[-1]["messages"]))

    def verify_reply(self, lines, name: str = "verify.py") -> str:
        return self.script_reply("".join(f"print({line!r})\n" for line in lines), name)

    def script_reply(self, code: str, name: str = "verify.py") -> str:
        return (f"Thought: run {name}.\n<code>\nopen({name!r}, 'w').write({code!r})\n"
                f"print(run_file({name!r}))\n</code>")

    def test_the_request_cap_holds_when_the_model_never_finishes(self) -> None:
        house = self.run_agent(lambda n: LOOP)
        self.assertEqual(len(house.bodies), self.solve.MAX_REQUESTS)

    def test_missing_environment_makes_no_model_call(self) -> None:
        os.environ.pop("MODEL_TOKEN")
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(self.solve.main(["solve", "--task-dir", str(self.task), "--out", str(self.out)]), 0)
        self.assertEqual(list(self.out.iterdir()), [])

    # --- version 04: v02 plus a reasoning budget, full input paths, a load reminder and a closing system reminder ---

    def test_write_run_and_finish_in_two_requests(self) -> None:
        house = self.run_agent(lambda n: reply_write_and_run(self.task, self.out) if n == 1 else FINISH)
        self.assertEqual(len(house.bodies), 2)
        self.assertEqual((self.out / "results.csv").read_text(encoding="utf-8").splitlines()[1], "a,3.0")
        system = house.bodies[0]["messages"][0]["content"]
        system = system if isinstance(system, str) else "".join(p.get("text", "") for p in system)
        self.assertIn("Each output ends with a <system-reminder> from the harness", system)

    def test_the_harness_speaks_last_in_a_system_reminder(self) -> None:
        house = self.run_agent(lambda n: [reply_write_and_run(self.task, self.out), LOOP, FINISH][min(n, 3) - 1])
        for body in house.bodies[1:]:
            text = json.dumps(body["messages"][-1]["content"])
            self.assertTrue(text.rstrip('"]} ').endswith("</system-reminder>"), text[-200:])
        self.assertIn("Steps left: 22.", json.dumps(house.bodies[1]["messages"][-1]))
        self.assertIn("Steps left: 21.", json.dumps(house.bodies[2]["messages"][-1]))

    def test_a_cut_reply_is_continued_from_its_last_complete_line(self) -> None:
        cut = ("Thought: write it all.\n<code>\nx = 20\ny = x + 1\nprint('part one', y)\nprint('cut in the mid", "length")
        rest = "print('part two', x * 2)\n</code>"
        house = self.run_agent(lambda n: [cut, rest, FINISH][min(n, 3) - 1])
        asked = house.bodies[1]["messages"]
        self.assertEqual(asked[-2]["role"], "assistant")  # the kept lines, then the request to go on
        kept = json.dumps(asked[-2])
        self.assertIn("print('part one', y)", kept)
        self.assertNotIn("cut in the mid", kept)  # the incomplete last line is dropped
        self.assertIn("Continue exactly from the next line", json.dumps(asked[-1]))
        third = json.dumps(house.bodies[2]["messages"][-1])
        self.assertIn("part one 21", third)  # the joined reply ran as one block
        self.assertIn("part two 40", third)
        self.assertNotIn("cut at the 4,000-token", third)  # continued, so no cut note

    def test_a_reply_still_cut_after_two_continuations_gets_the_note(self) -> None:
        cut = ("Thought: long.\n<code>\nx = 1\nprint(x)\n", "length")
        house = self.run_agent(lambda n: cut if n <= 3 else FINISH)
        fourth = json.dumps(house.bodies[3]["messages"][-1])
        reminder = fourth[fourth.rindex("<system-reminder>"):]
        self.assertIn("cut at the 4,000-token output limit", reminder)  # one reply, two continuations, still cut
        self.assertIn("Steps left: 21.", reminder)  # 3 requests used by one step: 21 requests remain

    def test_the_harness_checks_the_outputs_after_a_step_that_changed_them(self) -> None:
        (self.task / "instruction.md").write_text("Save /app/output/results.json and /app/output/table.csv.",
                                                  encoding="utf-8")
        bad = ("Thought: save.\n<code>\nimport json\njson.dump({'var': float('nan'), 'es': {}}, "
               f"open('{self.out.as_posix()}/results.json', 'w'))\nprint('saved')\n</code>")
        house = self.run_agent(lambda n: [bad, LOOP, FINISH, FINISH][min(n, 4) - 1])
        second = json.dumps(house.bodies[1]["messages"][-1])
        self.assertIn("Output check by the harness", second)
        self.assertIn("1 of 2 files named in the task are not saved yet: table.csv", second)
        self.assertIn("results.json: var is nan", second)
        self.assertIn("results.json: es is an empty object", second)
        self.assertNotIn("Output check", json.dumps(house.bodies[2]["messages"][-1]))  # outputs unchanged: no repeat
        held = json.dumps(house.bodies[3]["messages"][-1])  # the first final_answer is held once: table.csv missing
        self.assertIn("Not finished: the outputs would fail", held)
        self.assertEqual(len(house.bodies), 4)  # then the second final_answer is accepted

    def test_output_files_listed_in_an_output_section_are_found(self) -> None:
        import support

        text = ("# Task\nInputs:\n| `params.json` | settings |\n\n## Required Output Files\n| File | Contents |\n"
                "| `cross_rates.json` | crosses |\n| `params.json` | echo |\nAlso save `/app/output/extra.csv`.\n"
                "## Output Schemas\n`cross_rates.json` holds `bid`.\nThe score goes to reward.json.\n"
                "## Method\nRead `/app/data/order.json` and write `notes.md`.\n")
        self.assertEqual(support.named_outputs(text, frozenset({"params.json"})), ["cross_rates.json", "extra.csv"])

    def test_clean_outputs_get_a_short_confirmation(self) -> None:
        house = self.run_agent(lambda n: reply_write_and_run(self.task, self.out) if n == 1 else FINISH)
        self.assertIn("1 file(s) saved; all open", json.dumps(house.bodies[1]["messages"][-1]))
        self.assertEqual(len(house.bodies), 2)  # nothing to hold

    def test_the_load_reminder_repeats_until_something_is_loaded_at_most_three_times(self) -> None:
        os.environ.update(AGENT_SKILLS="all", AGENT_RETRIEVE="0")  # nothing preloaded, so the reminder shows
        house = self.run_agent(lambda n: [LOOP, LOOP, LOOP, LOOP, FINISH][min(n, 5) - 1])
        shown = ["Nothing is loaded yet" in json.dumps(b["messages"][-1]) for b in house.bodies[1:]]
        self.assertEqual(shown, [True, True, True, False])
        self.assertIn("do not guess them", json.dumps(house.bodies[1]["messages"][-1]))
        load = "Thought: load.\n<code>\nprint(load_helpers('risk'))\n</code>"
        house = self.run_agent(lambda n: load if n == 1 else FINISH)
        self.assertNotIn("Nothing is loaded yet", json.dumps(house.bodies[1]["messages"][-1]))

    def test_search_picks_helpers_and_a_clear_skill_and_delivers_them_after_call_1(self) -> None:
        os.environ["AGENT_SKILLS"] = "all"
        (self.task / "instruction.md").write_text(
            "Price European call and put options with Black-Scholes, compute delta, gamma and vega, and implied "
            "volatility from market option prices. Save results.csv.", encoding="utf-8")
        house = self.run_agent(lambda n: LOOP if n <= 2 else FINISH)
        first = json.dumps(house.bodies[0]["messages"])
        self.assertNotIn("Picked for this task", first)  # not in the first message: Super then wrote everything at once
        self.assertNotIn("HELPERS options ===", first)
        after = json.dumps(house.bodies[1]["messages"][-1])  # the output of call 1 carries them, as a load would
        self.assertIn("Picked for this task by matching its text", after)
        self.assertIn("HELPERS options", after)
        self.assertIn("SKILL derivatives-pricing", after)
        self.assertNotIn("HELPERS data", after)  # the generic group is never picked by search
        self.assertNotIn("Nothing is loaded yet", after)
        self.assertNotIn("Picked for this task", json.dumps(house.bodies[2]["messages"][-1]))  # once
        os.environ["AGENT_RETRIEVE"] = "0"
        house = self.run_agent(lambda n: LOOP if n == 1 else FINISH)
        self.assertNotIn("Picked for this task", json.dumps(house.bodies[1]["messages"][-1]))
        os.environ.update(AGENT_RETRIEVE="1", AGENT_PRELOAD="helpers:risk")  # a named preload wins over search
        house = self.run_agent(lambda n: LOOP if n == 1 else FINISH)
        after = json.dumps(house.bodies[1]["messages"][-1])
        self.assertIn("HELPERS risk", after)
        self.assertNotIn("HELPERS options", after)

    def test_a_close_skill_is_named_not_loaded(self) -> None:
        import retrieve

        skills = {"a": "bond yield curve bootstrap discount", "b": "bond option yield volatility"}
        load, groups, named = retrieve.pick("bond yield", skills, {})
        self.assertEqual((load, sorted(named)), ([], ["a", "b"]))  # too close to call: both named, none loaded
        load, groups, named = retrieve.pick("bootstrap the discount curve", skills, {"data": "csv read", "g": "curve"})
        self.assertEqual((load, groups), (["a"], ["g"]))

    def test_the_task_message_gives_full_input_paths(self) -> None:
        house = self.run_agent(lambda n: FINISH)
        task = json.dumps(house.bodies[0]["messages"][1])
        self.assertIn(f"- {(self.task / 'prices.csv').as_posix()} (", task)
        self.assertIn("such as /app/data/...; use these", task)

    def test_the_reasoning_budget_and_low_effort_are_sent(self) -> None:
        house = self.run_agent(lambda n: FINISH)
        body = house.bodies[0]
        self.assertEqual((body["max_tokens"], body["chat_template_kwargs"], body["reasoning_budget"]),
                         (4000, {"low_effort": True, "reasoning_budget": 1500}, 1500))
        os.environ.update(AGENT_REASONING_BUDGET="0", AGENT_LOW_EFFORT="0")
        try:
            house = self.run_agent(lambda n: FINISH)
        finally:
            os.environ.pop("AGENT_REASONING_BUDGET"), os.environ.pop("AGENT_LOW_EFFORT")
        self.assertNotIn("chat_template_kwargs", house.bodies[0])
        self.assertNotIn("reasoning_budget", house.bodies[0])

    def test_a_failing_script_shows_its_traceback_line(self) -> None:
        house = self.run_agent(lambda n: FAILING if n == 1 else FINISH)
        second = json.dumps(house.bodies[1]["messages"][-1])
        self.assertIn("return d['nope']", second)
        self.assertIn("Steps left: 22.", second)

    def test_a_rewrite_of_solve_py_is_refused_with_its_own_advice(self) -> None:
        write = reply_write_and_run(self.task, self.out)
        house = self.run_agent(lambda n: [write, write, FINISH][min(n, 3) - 1])
        second = json.dumps(house.bodies[2]["messages"][-1])
        self.assertIn("solve.py already exists, so it was not overwritten", second)
        self.assertIn("edit_file", second)
        self.assertNotIn("Put this computation in a script", second)  # the session hint would contradict it
        self.assertIn('edit_file(\\"solve.py\\", old_text, new_text)', json.dumps(house.bodies[0]["messages"][0]))

    def test_requests_never_exceed_24(self) -> None:
        house = self.run_agent(lambda n: LOOP)
        self.assertLessEqual(len(house.bodies), 24)


if __name__ == "__main__":
    unittest.main()
