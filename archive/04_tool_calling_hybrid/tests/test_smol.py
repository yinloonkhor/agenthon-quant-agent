"""Offline tests for agent version 3_8 (native tool calling, version 05/3_7, plus 3_6's output checks, cut-write
salvage and the python notebook). No network and no real model: the full-loop tests run the agent against a scripted
fake House server inside this process that answers with OpenAI `tool_calls`.

Run in the agent image (openai and smolagents are installed there):
  MSYS_NO_PATHCONV=1 docker run --rm --network=none -v "<this folder>:/agent38:ro" -v "<repo>:/repo:ro" -w /agent38 \
      --entrypoint python t1-smol:dev -m unittest discover -s tests
The task folders here are synthetic (with a made-up canary); no unit's card.toml, checks/ or manifest is read.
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
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer

HERE = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import support  # noqa: E402
import tools  # noqa: E402

CANARY = "0d6c1a52-9e3b-4c1f-8a77-5f2e9b3c4d10"  # made up for these tests

try:
    import openai  # noqa: F401
    HAVE_OPENAI = True
except ImportError:
    HAVE_OPENAI = False
try:
    import numpy  # noqa: F401
    import pandas  # noqa: F401
    HAVE_STACK = True
except ImportError:
    HAVE_STACK = False


def tmp() -> pathlib.Path:
    return pathlib.Path(tempfile.mkdtemp())


def fake_unit() -> pathlib.Path:
    """A task folder shaped like a unit: instruction with a canary line, an input, a card and a checks/ folder."""
    unit = tmp()
    (unit / "instruction.md").write_text(f"# canary: {CANARY}\nDouble each price.\n", encoding="utf-8")
    (unit / "card.toml").write_text(f"[contamination]\ncanary_guid = '{CANARY}'\n", encoding="utf-8")
    (unit / "manifest.json").write_text("{}", encoding="utf-8")
    (unit / "checks").mkdir()
    (unit / "checks" / "test_outputs.py").write_text("assert True\n", encoding="utf-8")
    return unit


class TestSupport(unittest.TestCase):
    def test_scrub_and_sweep_remove_the_canary(self) -> None:
        unit = fake_unit()
        support.CANARY_GUIDS.clear()
        support.load_canary(unit)
        text = support.scrub((unit / "instruction.md").read_text(encoding="utf-8"))
        self.assertNotIn(CANARY, text.lower())
        self.assertIn("Double each price", text)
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
        self.unit, self.work = fake_unit(), tmp()
        self.fns = tools.make_tools(self.unit, self.work, timeout_seconds=10)

    def test_a_write_over_the_size_limit_is_refused_with_how_to_split_it(self) -> None:
        write, append = self.fns["write_file"], self.fns["append_file"]
        long = "x = 1\n" * 1200  # 7,200 characters
        with self.assertRaises(tools.Refused) as caught:
            write("solve.py", long)
        self.assertIn("too long for one call", str(caught.exception))
        self.assertIn("then the rest with append_file", str(caught.exception))
        self.assertFalse((self.work / "solve.py").exists())  # nothing written
        write("solve.py", "x = 1\n" * 900)  # 5,400 characters: fine
        with self.assertRaises(tools.Refused):
            append("solve.py", long)
        self.assertIn("appended", append("solve.py", "y = 2\n"))

    def test_scripts_are_refused_in_the_output_folder(self) -> None:
        out = tmp()
        fns = tools.make_tools(self.unit, self.work, timeout_seconds=10, out_dir=out)
        with self.assertRaises(tools.Refused) as caught:
            fns["write_file"](str(out / "solve.py"), "print(1)\n")
        self.assertIn("scripts go in the work folder", str(caught.exception))
        with self.assertRaises(tools.Refused):  # the notebook's open() too
            fns["open"](out / "helper.py", "w")
        self.assertIn("wrote results.json", fns["write_file"](str(out / "results.json"), "{}"))  # deliverables fine
        self.assertIn("wrote solve.py", fns["write_file"]("solve.py", "print(1)\n"))  # the work folder is fine

    def test_an_existing_script_is_edited_not_rewritten(self) -> None:
        write, append = self.fns["write_file"], self.fns["append_file"]
        self.assertIn("wrote solve.py (2 lines)", write("solve.py", "x = 1\nprint(x)\n"))
        with self.assertRaises(FileExistsError) as caught:  # writing over it is refused, and says what to do
            write("solve.py", "x = 2\n")
        self.assertIn('edit_file("solve.py", old_text, new_text)', str(caught.exception))
        self.assertIn('append_file("solve.py", content)', str(caught.exception))
        self.assertIn("solve_2.py", str(caught.exception))
        self.assertEqual((self.work / "solve.py").read_text(encoding="utf-8"), "x = 1\nprint(x)\n")  # untouched
        append("solve.py", "print(x + 1)")  # a next section is appended
        write("notes.txt", "a")  # only scripts are protected
        write("notes.txt", "b")
        self.assertEqual((self.work / "notes.txt").read_text(encoding="utf-8"), "b")
        self.assertEqual(self.fns["run_file"]("solve.py"), "1\n2")
        (self.work / "empty.py").write_text("", encoding="utf-8")  # an empty script may be written
        write("empty.py", "print(3)\n")
        append("part.py", "print('new')\n")  # append creates a missing file
        self.assertEqual(self.fns["run_file"]("part.py"), "new")

    def test_a_file_that_is_already_broken_can_still_be_edited(self) -> None:
        edit = self.fns["edit_file"]
        (self.work / "solve.py").write_text("x = (1\ny = 2\nz = [3\n", encoding="utf-8")  # two syntax errors
        self.assertIn("still has a syntax error", edit("solve.py", "y = 2", "y = 20"))  # not refused (runs looped)
        self.assertIn("line 3", edit("solve.py", "x = (1", "x = (1)"))
        self.assertIn("parses again", edit("solve.py", "z = [3", "z = [3]"))
        with self.assertRaises(SyntaxError):  # once it parses, breaking it again is refused
            edit("solve.py", "y = 20", "y = (20")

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

    def test_read_file_numbers_lines_and_pages(self) -> None:
        (self.work / "long.py").write_text("\n".join(f"x{i} = {i}" for i in range(10)) + "\n", encoding="utf-8")
        text = self.fns["read_file"]("long.py", offset=2, limit=3)
        self.assertEqual(text.splitlines()[:3], ["    3  x2 = 2", "    4  x3 = 3", "    5  x4 = 4"])
        self.assertIn("read on with offset=5", text)
        self.assertNotIn("read on", self.fns["read_file"]("long.py"))
        with self.assertRaises(FileNotFoundError):
            self.fns["read_file"]("nope.txt")

    def test_a_script_cannot_take_a_module_name(self) -> None:
        with self.assertRaises(tools.Refused) as caught:
            self.fns["write_file"]("inspect.py", "x = 1\n")  # the name that broke numpy in a real run
        self.assertIn("inspect_task.py", str(caught.exception))
        self.assertFalse((self.work / "inspect.py").exists())
        with self.assertRaises(tools.Refused):
            self.fns["append_file"]("random.py", "x = 1\n")
        self.fns["write_file"]("inspect_data.py", "print('ok')\n")  # ordinary names are fine
        self.assertEqual(self.fns["run_file"]("inspect_data.py"), "ok")
        (self.work / "random.py").write_text("x = 1\n", encoding="utf-8")  # written by a script, past write_file
        with self.assertRaises(tools.Refused) as caught:
            self.fns["run_file"]("inspect_data.py")
        self.assertIn("os.rename('random.py', 'random_task.py')", str(caught.exception))

    def test_the_graders_files_are_refused(self) -> None:
        for path in (self.unit / "card.toml", self.unit / "manifest.json", self.unit / "checks" / "test_outputs.py"):
            with self.assertRaises(PermissionError):
                self.fns["read_file"](str(path))
            with self.assertRaises(PermissionError):
                self.fns["write_file"](str(path), "x")
            with self.assertRaises(PermissionError):
                self.fns["edit_file"](str(path), "x", "y")
        self.assertIn("Double each price", self.fns["read_file"](str(self.unit / "instruction.md")))

    def test_library_frames_are_collapsed_and_own_frames_kept(self) -> None:
        tb = "\n".join([
            "rows 3",
            "Traceback (most recent call last):",
            '  File "/work/solve.py", line 5, in <module>',
            "    pick(df)",
            '  File "/work/solve.py", line 4, in pick',
            '    return frame["missing_col"]',
            '  File "/lib/pandas/core/frame.py", line 4378, in __getitem__',
            "    indexer = self.columns.get_loc(key)",
            '  File "/lib/pandas/core/indexes/base.py", line 3648, in get_loc',
            "    raise KeyError(key) from err",
            "KeyError: 'missing_col'",
        ])
        out = tools.condense_traceback(tb, ("/work",))
        self.assertIn('File "/work/solve.py", line 4, in pick', out)
        self.assertIn("[... 1 library frame ...]", out)
        self.assertIn("raise KeyError(key) from err", out)
        self.assertNotIn("frame.py", out)

    def test_run_file_returns_output_and_raises_with_the_full_traceback(self) -> None:
        run_file = self.fns["run_file"]
        (self.work / "ok.py").write_text("import json\nprint('rows', 3)\n", encoding="utf-8")
        self.assertEqual(run_file("ok.py"), "rows 3")
        (self.work / "bad.py").write_text("def inner(v):\n    return v['missing_key']\n\ninner({})\n", encoding="utf-8")
        with self.assertRaises(tools.ScriptFailed) as caught:
            run_file("bad.py")
        message = str(caught.exception)
        self.assertIn("KeyError: 'missing_key'", message)
        self.assertIn("line 2, in inner", message)
        self.assertIn("return v['missing_key']", message)
        with self.assertRaises(FileNotFoundError):
            run_file("nope.py")

    @unittest.skipUnless(HAVE_STACK, "needs numpy and scipy (present in the agent image)")
    def test_a_script_can_import_the_helpers(self) -> None:
        fns = tools.make_tools(self.unit, self.work, timeout_seconds=30, import_paths=(str(HERE),))
        fns["write_file"]("use_helpers.py", "from helpers.options import bs_price\n"
                          "print(round(float(bs_price(42, 40, 0.5, 0.1, 0.2)), 2))\n")
        self.assertEqual(fns["run_file"]("use_helpers.py"), "4.76")

    @unittest.skipUnless(os.name == "posix", "process groups need a POSIX system")
    def test_a_slow_script_is_stopped(self) -> None:
        (self.work / "slow.py").write_text("import time\ntime.sleep(60)\n", encoding="utf-8")
        started = time.monotonic()
        with self.assertRaises(TimeoutError):
            self.fns["run_file"]("slow.py", timeout=3)
        self.assertLess(time.monotonic() - started, 15)


@unittest.skipUnless(HAVE_OPENAI, "solve imports cleanly in the agent image")
class TestCutRecovery(unittest.TestCase):
    def setUp(self) -> None:
        import solve

        self.solve = solve

    def test_content_cut_mid_escape_keeps_complete_lines(self) -> None:
        recover = self.solve.recover_cut_write
        self.assertEqual(recover('{"path": "a.py", "content": "x = 1\\ny = \\'), ("a.py", "x = 1\n"))  # after "\"
        self.assertEqual(recover('{"path": "a.py", "content": "s = \\"q\\"\\nt = \\u00'), ("a.py", 's = "q"\n'))
        self.assertEqual(recover('{"path": "a.py", "content": "e = \\ud83d\\ude00\\nf = \\ud83d'),
                         ("a.py", "e = \U0001F600\n"))  # a surrogate pair, then one cut between its halves
        self.assertEqual(recover('{"content": "x = 1\\n", "path": "a.p'), None)  # the path is cut
        self.assertEqual(recover('{"path": "a.py", "content": "x = 1'), None)  # no complete line
        self.assertEqual(recover('{"path": "a.py", "content": "x = 1\\ny = 2", "run": tr'), ("a.py", "x = 1\ny = 2"))
        self.assertEqual(recover('{"run": true, "path": "a.py", "content": "\\tx\\\\n\\n'), ("a.py", "\tx\\n\n"))

    def test_a_slow_notebook_call_is_reported_and_the_session_waits(self) -> None:
        saved = self.solve.STEP_TIMEOUT_SEC
        self.solve.STEP_TIMEOUT_SEC = 1
        try:
            notebook = self.solve.Notebook({})
            started = time.monotonic()
            ok, text = notebook("import time\ntime.sleep(3)\ndone = 1")
            self.assertLess(time.monotonic() - started, 2.5)
            self.assertFalse(ok)
            self.assertIn("still running after 1 seconds", text)
            self.assertIn("still running, so this code did not run", notebook("print(1)")[1])
            time.sleep(2.5)
            self.assertEqual(notebook("print(done)"), (True, "1"))
        finally:
            self.solve.STEP_TIMEOUT_SEC = saved


SOLVE_CODE = '''import pandas as pd
df = pd.read_csv("{task}/prices.csv")
assert df["T"].notna().all()
out = pd.DataFrame({{"id": df["id"], "double": df["price"] * {factor}}})
out.to_csv("{out}/results.csv", index=False)
print(out.shape)
'''


class FakeHouse:
    """A scripted OpenAI-compatible endpoint on localhost that records every request body. replies(n) gives the n-th
    reply: a list of (tool name, arguments) pairs (arguments a dict, or a raw string for a broken call), plain text
    (no tool call), or a dict {"calls": [...], "content": str, "finish": str}."""

    def __init__(self, replies, refuse=None) -> None:
        self.replies, self.bodies, self.refused = replies, [], []
        house = self

        class Handler(BaseHTTPRequestHandler):
            def send(self, code: int, payload: dict) -> None:
                data = json.dumps(payload).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_POST(self):  # noqa: N802
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if refuse is not None and refuse(body):  # a request refused before admission (HTTP 400)
                    house.refused.append(body)
                    self.send(400, {"error": {"message": "unsupported parameter", "type": "invalid_request_error"}})
                    return
                house.bodies.append(body)
                n = len(house.bodies)
                spec = house.replies(n)
                if isinstance(spec, str):
                    spec = {"content": spec, "calls": []}
                elif isinstance(spec, list):
                    spec = {"calls": spec}
                calls = [{"id": f"call_{n}_{i}", "type": "function",
                          "function": {"name": name, "arguments": args if isinstance(args, str) else json.dumps(args)}}
                         for i, (name, args) in enumerate(spec.get("calls", []))]
                message = {"role": "assistant", "content": spec.get("content")}
                if calls:
                    message["tool_calls"] = calls
                finish = spec.get("finish", "tool_calls" if calls else "stop")
                self.send(200, {"id": "x", "object": "chat.completion", "created": 0, "model": body.get("model"),
                                "choices": [{"index": 0, "message": message, "finish_reason": finish}],
                                "usage": {"prompt_tokens": 10, "completion_tokens": 10, "total_tokens": 20}})

            def log_message(self, *a):
                pass

        self.server = HTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server.server_port}"

    def close(self) -> None:
        self.server.shutdown()


FINISH = [("final_answer", {"answer": "done"})]


def last(body: dict) -> dict:
    return body["messages"][-1]


@unittest.skipUnless(HAVE_OPENAI and HAVE_STACK, "openai and pandas are installed in the agent image")
class TestFullLoop(unittest.TestCase):
    def setUp(self) -> None:
        import solve

        self.solve = solve
        self.task, self.out, self.work = tmp(), tmp(), tmp()
        (self.task / "instruction.md").write_text("Double each price and save results.csv.", encoding="utf-8")
        (self.task / "prices.csv").write_text("id,price,T\na,1.5,0.5\nb,2.0,1.0\n", encoding="utf-8")
        self.saved_cwd = os.getcwd()
        os.environ.update(MODEL_TOKEN="t", MODEL_NAME="m", AGENT_WORKDIR=str(self.work), AGENT_SKILLS="none")

    def tearDown(self) -> None:
        os.chdir(self.saved_cwd)
        for k in ("MODEL_ENDPOINT", "MODEL_TOKEN", "MODEL_NAME", "AGENT_WORKDIR", "AGENT_SKILLS", "AGENT_RETRIEVE",
                  "AGENT_PRELOAD", "QFBENCH_SEED"):
            os.environ.pop(k, None)

    def write_solve(self, factor: int = 2, run: bool = True, name: str = "solve.py") -> list:
        code = SOLVE_CODE.format(task=self.task.as_posix(), out=self.out.as_posix(), factor=factor)
        return [("write_file", {"path": name, "content": code, "run": run})]

    def run_agent(self, replies, refuse=None) -> FakeHouse:
        house = FakeHouse(replies, refuse)
        os.environ["MODEL_ENDPOINT"] = house.url
        err = io.StringIO()
        try:
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err):
                self.assertEqual(self.solve.main(["solve", "--task-dir", str(self.task), "--out", str(self.out)]), 0)
        finally:
            house.close()
        house.log = err.getvalue()
        return house

    def test_write_with_run_then_final_answer_in_two_requests(self) -> None:
        house = self.run_agent(lambda n: self.write_solve() if n == 1 else FINISH)
        self.assertEqual(len(house.bodies), 2)
        self.assertEqual((self.out / "results.csv").read_text(encoding="utf-8").splitlines()[1], "a,3.0")
        system = house.bodies[0]["messages"][0]["content"]
        self.assertIn("Each tool result ends with a <system-reminder> from the harness", system)
        self.assertIn('edit_file("solve.py", old_text, new_text, run=true)', system)
        self.assertEqual([t["function"]["name"] for t in house.bodies[0]["tools"]],
                         ["write_file", "append_file", "edit_file", "run_file", "python", "read_file", "load_helpers",
                          "final_answer"])  # AGENT_SKILLS=none: no load_skill
        second = house.bodies[1]["messages"]
        self.assertEqual(second[-2]["role"], "assistant")  # the native history: the call, then its result
        self.assertEqual(second[-2]["tool_calls"][0]["function"]["name"], "write_file")
        self.assertEqual(json.loads(second[-2]["tool_calls"][0]["function"]["arguments"])["path"], "solve.py")
        self.assertEqual((second[-1]["role"], second[-1]["tool_call_id"]), ("tool", "call_1_0"))
        self.assertIn("--- output of solve.py ---\n(2, 2)", second[-1]["content"])
        self.assertTrue(second[-1]["content"].endswith("Steps left: 23.\n</system-reminder>"))
        self.assertIn("[smol] tool write_file solve.py ok; run ok", house.log)
        self.assertIn("[smol] tool final_answer - ok", house.log)
        self.assertIn("[smol] requests used: 2; elapsed", house.log)

    def test_an_overwrite_is_refused_with_its_message(self) -> None:
        house = self.run_agent(lambda n: [self.write_solve(), self.write_solve(factor=5), FINISH][min(n, 3) - 1])
        result = last(house.bodies[2])["content"]
        self.assertIn("REFUSED: solve.py already exists, so it was not overwritten", result)
        self.assertIn('append_file("solve.py", content)', result)
        self.assertIn("[smol] tool write_file solve.py refused", house.log)
        self.assertEqual((self.out / "results.csv").read_text(encoding="utf-8").splitlines()[1], "a,3.0")  # factor 2

    def test_edit_file_with_run(self) -> None:
        edit = [("edit_file", {"path": "solve.py", "old_text": "* 3", "new_text": "* 2", "run": True})]
        house = self.run_agent(lambda n: [self.write_solve(factor=3), edit, FINISH][min(n, 3) - 1])
        self.assertEqual((self.out / "results.csv").read_text(encoding="utf-8").splitlines()[1], "a,3.0")
        result = last(house.bodies[2])["content"]
        self.assertIn("edited solve.py: 1 replacement(s)", result)
        self.assertIn("--- output of solve.py ---\n(2, 2)", result)
        self.assertIn("[smol] tool edit_file solve.py ok; run ok", house.log)

    def test_a_failing_run_shows_its_traceback_and_a_bad_edit_its_message(self) -> None:
        broken = [("write_file", {"path": "broken.py", "content": "def f(d):\n    return d['nope']\nf({})\n",
                                  "run": True})]
        bad_edit = [("edit_file", {"path": "broken.py", "old_text": "missing text", "new_text": "x"})]
        house = self.run_agent(lambda n: [broken, bad_edit, FINISH][min(n, 3) - 1])
        first = last(house.bodies[1])["content"]
        self.assertIn("wrote broken.py", first)
        self.assertIn("return d['nope']", first)
        self.assertIn("[smol] tool write_file broken.py ok; run error (ScriptFailed)", house.log)
        self.assertIn("ERROR: ValueError: edit_file: could not find the old text", last(house.bodies[2])["content"])
        self.assertIn("[smol] tool edit_file broken.py error (ValueError)", house.log)

    def test_sections_and_several_calls_in_one_reply_run_in_order(self) -> None:
        reply = [("write_file", {"path": "two.py", "content": "x = 1\n"}),
                 ("append_file", {"path": "two.py", "content": "print(x + 1)\n", "run": True}),
                 ("read_file", {"path": "two.py"})]
        house = self.run_agent(lambda n: reply if n == 1 else FINISH)
        messages = house.bodies[1]["messages"]
        self.assertEqual([m["role"] for m in messages[-4:]], ["assistant", "tool", "tool", "tool"])
        self.assertIn("wrote two.py", messages[-3]["content"])
        self.assertIn("--- output of two.py ---\n2", messages[-2]["content"])
        self.assertIn("    2  print(x + 1)", messages[-1]["content"])
        self.assertIn("<system-reminder>", messages[-1]["content"])  # the reminder only after the last result
        self.assertNotIn("<system-reminder>", messages[-2]["content"])

    def test_final_answer_next_to_other_calls(self) -> None:
        house = self.run_agent(lambda n: self.write_solve() + FINISH)
        self.assertEqual(len(house.bodies), 1)
        self.assertTrue((self.out / "results.csv").exists())

    def test_the_request_cap_holds_at_24(self) -> None:
        house = self.run_agent(lambda n: [("run_file", {"path": "missing.py"})])
        self.assertEqual(len(house.bodies), self.solve.MAX_REQUESTS)
        self.assertEqual(self.solve.MAX_REQUESTS, 24)
        self.assertIn("Steps left: 1.", last(house.bodies[-1])["content"])
        self.assertIn("[smol] requests used: 24;", house.log)

    def test_the_reasoning_settings_are_in_the_request_body(self) -> None:
        house = self.run_agent(lambda n: FINISH)
        body = house.bodies[0]
        self.assertEqual((body["max_tokens"], body["chat_template_kwargs"], body["reasoning_budget"]),
                         (4000, {"low_effort": True, "reasoning_budget": 1500}, 1500))
        self.assertEqual((body["temperature"], body["top_p"]), (1.0, 0.95))
        for absent in ("tool_choice", "stop", "continue_final_message", "add_generation_prompt", "seed"):
            self.assertNotIn(absent, body)
        os.environ.update(AGENT_REASONING_BUDGET="0", AGENT_LOW_EFFORT="0")
        try:
            house = self.run_agent(lambda n: FINISH)
        finally:
            os.environ.pop("AGENT_REASONING_BUDGET"), os.environ.pop("AGENT_LOW_EFFORT")
        self.assertNotIn("chat_template_kwargs", house.bodies[0])

    def test_the_seed_is_sent_and_dropped_if_refused(self) -> None:
        os.environ["QFBENCH_SEED"] = "1234"
        house = self.run_agent(lambda n: self.write_solve() if n == 1 else FINISH)
        self.assertEqual([b.get("seed") for b in house.bodies], [1234, 1234])
        house = self.run_agent(lambda n: FINISH, refuse=lambda body: "seed" in body)
        self.assertEqual((len(house.refused), len(house.bodies)), (1, 1))
        self.assertNotIn("seed", house.bodies[0])

    def test_bm25_picks_arrive_with_the_first_result_not_the_first_message(self) -> None:
        os.environ["AGENT_SKILLS"] = "all"
        (self.task / "instruction.md").write_text(
            "Price European call and put options with Black-Scholes, compute delta, gamma and vega, and implied "
            "volatility from market option prices. Save results.csv.", encoding="utf-8")
        inspect_call = [("write_file", {"path": "inspect_inputs.py", "content": "print('rows', 2)\n", "run": True})]
        house = self.run_agent(lambda n: inspect_call if n == 1 else (self.write_solve(name="s2.py") if n == 2
                                                                         else FINISH))
        first = json.dumps(house.bodies[0]["messages"])
        self.assertNotIn("Picked for this task", first)
        self.assertNotIn("HELPERS options ===", first)
        self.assertIn("load_skill", [t["function"]["name"] for t in house.bodies[0]["tools"]])
        after = last(house.bodies[1])
        self.assertEqual(after["role"], "tool")
        self.assertIn("--- output of inspect_inputs.py ---\nrows 2", after["content"])
        self.assertIn("LOADED (full text, not cut):\nPicked for this task by matching its text", after["content"])
        self.assertIn("HELPERS options", after["content"])
        self.assertIn("SKILL derivatives-pricing", after["content"])
        self.assertTrue(after["content"].endswith("</system-reminder>"))
        self.assertNotIn("Picked for this task", last(house.bodies[2])["content"])  # once

    def test_load_tools_and_the_load_reminder(self) -> None:
        os.environ.update(AGENT_SKILLS="all", AGENT_RETRIEVE="0")
        loop = [("read_file", {"path": "missing.txt"})]
        load = [("load_helpers", {"group": "risk"}), ("load_skill", {"name": "options-pricing"})]
        house = self.run_agent(lambda n: [loop, load, FINISH][min(n, 3) - 1])
        self.assertIn("Nothing is loaded yet", last(house.bodies[1])["content"])
        results = house.bodies[2]["messages"][-2:]
        self.assertIn("HELPERS risk loaded", results[0]["content"])
        self.assertIn("ERROR: ValueError: no skill 'options-pricing'", results[1]["content"])
        self.assertIn("=== HELPERS risk ===", results[1]["content"])  # the loaded text follows the step's results
        self.assertNotIn("Nothing is loaded yet", results[1]["content"])
        self.assertIn("[smol] tool load_helpers risk ok", house.log)

    def test_a_cut_call_gets_its_note_and_goes_back_as_empty_arguments(self) -> None:
        # 3_8: no complete line of content, so nothing can be salvaged (3_7 used "import pandas as pd\\nx = ", whose
        # first line 3_8 now saves; see test_a_cut_write_file_is_salvaged_and_continued)
        cut = {"calls": [("write_file", '{"path": "solve.py", "content": "import pandas as pd')],
               "finish": "length"}
        house = self.run_agent(lambda n: [cut, FINISH][min(n, 2) - 1])
        messages = house.bodies[1]["messages"]
        self.assertEqual(messages[-2]["tool_calls"][0]["function"]["arguments"], "{}")
        self.assertIn("were not a complete JSON object", messages[-1]["content"])
        reminder = messages[-1]["content"][messages[-1]["content"].rindex("<system-reminder>"):]
        self.assertIn("cut at the 4,000-token output limit", reminder)
        self.assertFalse((self.work / "solve.py").exists())

    def test_a_cut_reply_that_lost_its_call_says_so_and_asks_for_smaller_parts(self) -> None:
        lost = {"calls": [], "content": "", "finish": "length"}  # what the House route returns for a cut call
        house = self.run_agent(lambda n: [lost, FINISH][min(n, 2) - 1])
        note = last(house.bodies[1])["content"]
        self.assertIn("its tool call was lost: nothing was written or run", note)
        self.assertIn("parts of at most about 120 lines", note)

    def test_aliases_are_accepted_and_unknown_fields_named(self) -> None:
        call = [("write_file", {"file_path": "solve.py", "contents": "print(6 * 7)\n", "run": True, "language": "py"})]
        house = self.run_agent(lambda n: [call, FINISH][min(n, 2) - 1])
        result = house.bodies[1]["messages"][-1]["content"]
        self.assertIn("wrote solve.py", result)
        self.assertIn("42", result)  # it ran
        self.assertIn("(ignored argument(s): language)", result)
        self.assertIn("ignored argument(s) ['language']", house.log)

    def test_a_field_that_would_change_the_meaning_is_refused_not_guessed(self) -> None:
        (self.work / "notes.txt").write_text("keep\n", encoding="utf-8")
        call = [("write_file", {"path": "notes.txt", "content": "more\n", "mode": "a"})]
        house = self.run_agent(lambda n: [call, FINISH][min(n, 2) - 1])
        result = house.bodies[1]["messages"][-1]["content"]
        self.assertIn("write_file has no field mode", result)
        self.assertIn("use append_file", result)
        self.assertEqual((self.work / "notes.txt").read_text(encoding="utf-8"), "keep\n")  # untouched

    def test_missing_fields_get_a_precise_message_and_are_logged(self) -> None:
        call = [("edit_file", {"path": "solve.py", "new_text": "x = 2\n"})]
        house = self.run_agent(lambda n: [call, FINISH][min(n, 2) - 1])
        result = house.bodies[1]["messages"][-1]["content"]
        self.assertIn("edit_file takes (path, old_text, new_text", result)
        self.assertIn("it received (new_text, path)", result)
        self.assertIn("bad arguments: got new_text, path", house.log)

    def test_write_file_takes_code_as_its_content(self) -> None:
        call = [("write_file", {"path": "solve.py", "code": "print(6 * 7)\n", "run": True})]  # as Super sent it
        house = self.run_agent(lambda n: [call, FINISH][min(n, 2) - 1])
        result = house.bodies[1]["messages"][-1]["content"]
        self.assertIn("wrote solve.py", result)
        self.assertIn("42", result)
        self.assertNotIn("ignored argument(s)", result)
        import solve
        both, ignored, problem = solve.normalize_arguments("write_file", {"path": "a.py", "content": "x", "code": "y"})
        self.assertEqual((both["content"], problem), ("x", ""))  # the real field name wins; the alias is not used

    def test_the_notebook_accepts_source_for_code(self) -> None:
        call = [("python", {"source": "print(2 + 3)"})]
        house = self.run_agent(lambda n: [call, FINISH][min(n, 2) - 1])
        self.assertIn("5", house.bodies[1]["messages"][-1]["content"])

    def test_a_section_added_without_running_is_pointed_out(self) -> None:
        add = [("write_file", {"path": "solve.py", "content": "x = 1\n"})]
        house = self.run_agent(lambda n: [add, FINISH][min(n, 2) - 1])
        self.assertIn("Not run yet. Run each section as you add it", house.bodies[1]["messages"][-1]["content"])

    def test_a_run_that_saves_none_of_the_named_files_is_told_once(self) -> None:
        (self.task / "instruction.md").write_text(
            "Compute.\n\n## Required Output Files\n| `results.json` | values |\n| `table.csv` | rows |\n",
            encoding="utf-8")
        compute = [("write_file", {"path": "solve.py", "content": "x = 2\nprint(x * 3)\n", "run": True})]
        more = [("append_file", {"path": "solve.py", "content": "print(x + 1)\n", "run": True})]
        house = self.run_agent(lambda n: [compute, more, FINISH, FINISH][min(n, 4) - 1])
        first = last(house.bodies[1])["content"]
        self.assertIn("none of the 2 files named in the task is saved yet", first)
        self.assertIn("Save each output file in the section that computes it", first)
        self.assertNotIn("none of the 2 files", last(house.bodies[2])["content"])  # once only

    def test_missing_named_files_are_pointed_out_once_when_few_requests_remain(self) -> None:
        (self.task / "instruction.md").write_text(
            "Compute.\n\n## Outputs\n| `results.json` | values |\n", encoding="utf-8")
        look = [("python", {"code": "print(1)"})]
        house = self.run_agent(lambda n: look if n < 21 else FINISH)
        told = [i for i, b in enumerate(house.bodies) if "Few requests are left" in last(b)["content"]]
        self.assertEqual(len(told), 1)  # once
        self.assertIn("1 of 1 files named in the task are still not saved: results.json", last(house.bodies[told[0]])["content"])
        self.assertGreaterEqual(told[0], 18)  # only near the end (6 or fewer requests left)

    def test_the_watchdog_is_set_and_cancelled_when_the_run_ends(self) -> None:
        house = self.run_agent(lambda n: FINISH)
        self.assertEqual(self.solve.WATCHDOG, [])  # cancelled at the end: a test run must not be killed later
        self.assertEqual(len(house.bodies), 1)

    def test_replies_without_a_tool_call_are_nudged_then_end_the_run(self) -> None:
        house = self.run_agent(lambda n: "I think the answer is 3.")
        self.assertEqual(len(house.bodies), 2)
        nudge = last(house.bodies[1])
        self.assertEqual(nudge["role"], "user")
        self.assertIn("had no tool call, so nothing ran", nudge["content"])

    def test_the_task_message_gives_full_input_paths(self) -> None:
        house = self.run_agent(lambda n: FINISH)
        task = house.bodies[0]["messages"][1]["content"]
        self.assertIn(f"- {(self.task / 'prices.csv').as_posix()} (", task)
        self.assertIn("such as /app/data/...; use these", task)

    # --- version 3_8 ---

    def test_output_check_note_after_a_change_and_the_final_hold(self) -> None:
        (self.task / "instruction.md").write_text(
            "Double each price. Save `/app/output/results.csv` and `/app/output/summary.json`.", encoding="utf-8")
        summary = [("python", {"code": "import json\n"
                                       f"with open(r'{self.out.as_posix()}/summary.json', 'w') as fh:\n"
                                       "    fh.write(json.dumps({'n': 2}))"})]
        look = [("read_file", {"path": "solve.py", "limit": 2})]
        house = self.run_agent(lambda n: [self.write_solve(), look, FINISH, summary, FINISH][min(n, 5) - 1])
        self.assertEqual(len(house.bodies), 5)
        first = last(house.bodies[1])["content"]
        reminder = first[first.rindex("<system-reminder>"):]
        self.assertIn("Output check by the harness (fix these in your code and save again):\n"
                      "- 1 of 2 files named in the task are not saved yet: summary.json", reminder)
        self.assertNotIn("prices.csv", reminder)
        self.assertNotIn("Output check", last(house.bodies[2])["content"])  # nothing changed: no note
        held = last(house.bodies[3])["content"]
        self.assertTrue(held.startswith("Not finished: the outputs would fail before any number is checked:\n"
                                        "- 1 of 2 files named in the task are not saved yet: summary.json"))
        self.assertIn('then call final_answer("done").', held)
        self.assertIn("Output check by the harness: 2 file(s) saved; all open", last(house.bodies[4])["content"])
        self.assertIn("[smol] final_answer held back once:", house.log)
        self.assertIn("[smol] tool final_answer - held", house.log)
        self.assertIn("[smol] note: output check found 1 problem(s)", house.log)
        self.assertIn("[smol] tool final_answer - ok", house.log)  # the second final_answer ends the run

    def test_the_hold_is_used_once(self) -> None:
        (self.task / "instruction.md").write_text("Save `/app/output/missing.json`.", encoding="utf-8")
        house = self.run_agent(lambda n: FINISH)
        self.assertEqual(len(house.bodies), 2)
        self.assertIn("missing.json", last(house.bodies[1])["content"])

    def test_a_cut_write_file_is_salvaged_and_continued(self) -> None:
        content = 'x = 1\ny = "a\\tbé"\nprint(x, len(y))\nz = "é"\n'
        full = json.dumps({"path": "solve.py", "content": content, "run": True})  # é escaped (ensure_ascii)
        raw = full[:full.rindex("\\u00e9") + 4]  # cut in the middle of the last é escape
        cut = {"calls": [("write_file", raw)], "finish": "length"}
        more = [("append_file", {"path": "solve.py", "content": "print('done')\n", "run": True})]
        house = self.run_agent(lambda n: [cut, more, FINISH][min(n, 3) - 1])
        self.assertEqual((self.work / "solve.py").read_text(encoding="utf-8"),
                         'x = 1\ny = "a\\tbé"\nprint(x, len(y))\nprint(\'done\')\n')
        messages = house.bodies[1]["messages"]
        self.assertEqual(json.loads(messages[-2]["tool_calls"][0]["function"]["arguments"]),
                         {"path": "solve.py", "content": 'x = 1\ny = "a\\tbé"\nprint(x, len(y))\n'})
        result = messages[-1]["content"]
        self.assertTrue(result.startswith(
            "Your write_file call was cut at the output limit; its first 3 complete lines were saved to solve.py. "
            "Continue with append_file(\"solve.py\", ...), starting from the line after: print(x, len(y)); "
            "then run it."))
        self.assertNotIn("output limit, so its tool call", result)  # no cut note: the result says what happened
        self.assertNotIn("--- output of", result)  # nothing ran
        self.assertIn("--- output of solve.py ---\n1 4\ndone", last(house.bodies[2])["content"])
        self.assertIn("[smol] note: cut write_file salvaged 3 lines to solve.py", house.log)

    def test_salvage_stops_after_two_in_a_row_for_the_same_file(self) -> None:
        cut = {"calls": [("append_file", '{"path": "part.py", "content": "a = 1\\nb = ')], "finish": "length"}
        house = self.run_agent(lambda n: cut if n <= 3 else FINISH)
        self.assertEqual((self.work / "part.py").read_text(encoding="utf-8"), "a = 1\na = 1\n")
        self.assertIn("first 1 complete lines were saved", last(house.bodies[2])["content"])
        third = last(house.bodies[3])["content"]
        self.assertIn("were not a complete JSON object", third)
        self.assertIn("cut at the 4,000-token output limit", third)
        self.assertEqual(house.log.count("salvaged 1 lines to part.py"), 2)
        self.assertIn("not salvaged (2 salvages in a row already)", house.log)

    def test_the_python_tool_keeps_state_and_reports_errors(self) -> None:
        first, failing = "x = 21\nprint('x is', x)", "d = {'a': 1}\nprint('before')\nd['missing_key']"
        replies = [[("python", {"code": first})],
                   [("python", {"code": "print(x * 2)\nx * 3"})],
                   [("python", {"code": failing})],
                   [("python", {"code": f"import pandas as pd\nprint(pd.read_csv(r'{self.task.as_posix()}/prices.csv').shape)"})],
                   FINISH]
        house = self.run_agent(lambda n: replies[min(n, 5) - 1])
        self.assertTrue(last(house.bodies[1])["content"].startswith("x is 21"))
        self.assertTrue(last(house.bodies[2])["content"].startswith("42\nOut: 63"))
        error = last(house.bodies[3])["content"]
        self.assertTrue(error.startswith("Execution logs:\nbefore\nERROR: "))
        self.assertIn("Code execution failed at line", error)
        self.assertIn("KeyError", error)
        self.assertIn("line 3: d['missing_key']", error)
        self.assertTrue(last(house.bodies[4])["content"].startswith("(2, 3)"))
        self.assertIn(f"[smol] tool python - 2 lines, {len(first)} characters ok", house.log)
        self.assertIn(f"[smol] tool python - 3 lines, {len(failing)} characters error: ", house.log)

    def test_the_notebook_open_refuses_grader_files_and_script_rewrites(self) -> None:
        (self.task / "card.toml").write_text("[contamination]\ncanary_guid = 'x'\n", encoding="utf-8")
        code1 = f"open(r'{self.task.as_posix()}/card.toml').read()"
        house = self.run_agent(lambda n: [self.write_solve(),
                                          [("python", {"code": code1}),
                                           ("python", {"code": "open('solve.py', 'w').write('x = 1')"})],
                                          FINISH][min(n, 3) - 1])
        results = house.bodies[2]["messages"][-2:]
        self.assertIn("PermissionError", results[0]["content"])
        self.assertIn("so it was not overwritten", results[1]["content"])
        self.assertNotIn("[The notebook reports only", results[1]["content"])

    def test_missing_environment_makes_no_model_call(self) -> None:
        os.environ.pop("MODEL_TOKEN")
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(self.solve.main(["solve", "--task-dir", str(self.task), "--out", str(self.out)]), 0)
        self.assertEqual(list(self.out.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
