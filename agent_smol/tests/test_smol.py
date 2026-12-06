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

    # --- version 4_1 ---

    def test_named_outputs_keep_the_tasks_order(self) -> None:
        text = ("Write `/app/output/zeta.json` first.\n\n## Required Output Files\n| `cross_rates.json` | x |\n"
                "| `alpha.csv` | y |\n| `zeta.json` | again |\n| `prices.csv` | an input |\n\n## Notes\n`late.csv`\n"
                "Then save /output/beta.parquet.")
        self.assertEqual(support.named_outputs(text, frozenset({"prices.csv"})),
                         ["zeta.json", "cross_rates.json", "alpha.csv", "beta.parquet"])

    def test_a_json_example_is_matched_by_file_name_and_renamed_keys_are_named(self) -> None:
        text = ("Save `/app/output/vols.json` in this form:\n```json\n{\n  \"tenors\": {\"1\": <float>, \"5\": <float>,"
                " ...},\n  \"model\": \"<str>\",\n  \"curve\": <list of floats>\n}\n```\n"
                "and `/app/output/summary.json`:\n```json\n{\"n_obs\": <int>, \"mean\": 0.0}\n```\n")
        templates = support.json_templates(text)
        self.assertEqual([n for n, _ in templates], ["vols.json", "summary.json"])
        self.assertEqual(templates[0][1]["curve"], [])  # a list placeholder is any list
        out = tmp()
        (out / "vols.json").write_text(json.dumps({"tenors": {"1.0": 0.2, "5.0": 0.3}, "model": "svi",
                                                   "curve": [1.0, 2.0]}), encoding="utf-8")
        (out / "summary.json").write_text(json.dumps({"n_obs": 5, "mean": "0.12", "extra": 1}), encoding="utf-8")
        problems = support.output_problems(out, text)
        self.assertIn("vols.json.tenors: key(s) of the task's example missing: '1', '5'; saved key(s) not in the "
                      "example: '1.0', '5.0' (use the example's key names)", problems)
        self.assertIn("summary.json.mean is text ('0.12') where the task's example has a number", problems)
        self.assertFalse([p for p in problems if "extra" in p])  # an extra key alone is not a problem
        (out / "vols.json").write_text(json.dumps({"tenors": {"1": 0.2, "5": 0.3, "10": 0.4}, "model": "svi",
                                                   "curve": [1.0]}), encoding="utf-8")
        (out / "summary.json").write_text(json.dumps({"n_obs": 5, "mean": 0.12}), encoding="utf-8")
        self.assertEqual(support.output_problems(out, text), [])  # values and extra keys are never judged

    def test_an_unnamed_json_example_needs_half_its_keys_and_findings_are_capped(self) -> None:
        text = "Output format:\n```json\n{\"a\": <float>, \"b\": {\"x\": 1}, \"c\": [1], \"d\": 1, \"e\": 1}\n```\n"
        self.assertEqual(support.json_templates(text)[0][0], None)
        out = tmp()
        (out / "other.json").write_text(json.dumps({"z": 1}), encoding="utf-8")  # not the file it describes
        self.assertEqual(support.structure_problems(out, text), [])
        (out / "res.json").write_text(json.dumps({"a": {"v": 1}, "b": 2, "c": 3, "z": 1}), encoding="utf-8")
        found = support.structure_problems(out, text)
        self.assertEqual(len(found), support.STRUCTURE_PER_FILE)
        self.assertEqual(found[0], "res.json: key(s) of the task's example missing: 'd', 'e'; saved key(s) not in "
                                   "the example: 'z' (use the example's key names)")
        self.assertIn("res.json.a should be a single value (as in the task's example), not an object", found)


class TestTools(unittest.TestCase):
    def setUp(self) -> None:
        self.unit, self.work = fake_unit(), tmp()
        self.fns = tools.make_tools(self.unit, self.work, timeout_seconds=10)

    def test_a_write_over_the_size_limit_keeps_its_fitting_part(self) -> None:  # 6_4/6_5
        write, append = self.fns["write_file"], self.fns["append_file"]
        whole = "x = 1\n" * 1300  # 7,800 characters: within the limit
        self.assertNotIn("limit for one call", write("solve.py", whole))
        self.assertEqual((self.work / "solve.py").read_text(encoding="utf-8"), whole)
        long = "x = 1\n" * 2000  # 12,000 characters: the fitting part (most of it) is kept
        result = write("solve.py", long)
        self.assertIn("over the 8,000 limit for one call", result)
        kept = (self.work / "solve.py").read_text(encoding="utf-8")
        self.assertTrue(0.6 * len(long) <= len(kept) <= tools.ACCEPT_WRITE_CHARS and long.startswith(kept))
        # a long block that only parses as a short prefix: refused, not cut to a few lines (6_5)
        block = "x = 0\nvalues = [\n" + "    1,\n" * 2600 + "]\n"  # only "x = 0" parses before the end
        with self.assertRaises(tools.Refused) as caught:
            write("solve2.py", block)
        self.assertIn("too long for one call", str(caught.exception))
        self.assertFalse((self.work / "solve2.py").exists())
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

    def test_search_file_shows_matches_with_context(self) -> None:
        search = self.fns["search_file"]
        lines = [f"x{i} = {i}" for i in range(20)] + ["def save():", "    out.to_json('a.json')"]
        (self.work / "s.py").write_text("\n".join(lines) + "\n", encoding="utf-8")
        text = search("s.py", "to_json", context=1)
        self.assertEqual(text.splitlines(), [
            "1 line(s) of s.py (22 lines) contain 'to_json'; matching lines are marked >:",
            "   21  def save():", "   22>     out.to_json('a.json')"])
        both = search("s.py", "x1", context=0)  # x1, x10..x19: separate windows joined by --
        self.assertIn("    2> x1 = 1\n   --\n   11> x10 = 10\n   12> x11 = 11", both)
        self.assertEqual(search("s.py", "X1"), "no match for 'X1' in s.py (22 lines)")  # case-sensitive
        (self.work / "many.py").write_text("y = 1\n" * 40, encoding="utf-8")
        many = search("many.py", "y =")
        self.assertIn("40 line(s) of many.py (40 lines) contain 'y ='; the first 30 are shown", many)
        self.assertEqual(many.count(">"), 30 + 1)  # 30 marked lines, and the header's "marked >"
        self.assertNotIn("   31> ", many)
        with self.assertRaises(PermissionError):
            search(str(self.unit / "checks" / "test_outputs.py"), "assert")
        with self.assertRaises(FileNotFoundError):
            search("nope.py", "x")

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

    def test_request_view_shortens_a_copy_and_keeps_short_results(self) -> None:
        reminder = "\n\n<system-reminder>\nSteps left: 3.\n</system-reminder>"
        messages = [{"role": "system", "content": "S" * 2000}, {"role": "user", "content": "T" * 2000}]
        body_chars = {}
        for n in range(7):
            messages.append({"role": "assistant", "content": "A" * 900,
                             "tool_calls": [{"id": f"c{n}", "type": "function",
                                             "function": {"name": "python", "arguments": "{}"}}]})
            text = "short" if n == 1 else "h" * 300 + "m" * 1000 + "t" * 200
            messages.append({"role": "tool", "tool_call_id": f"c{n}", "content": text + reminder})
            body_chars[len(messages) - 1] = len(text)
        stored = json.dumps(messages)
        view = self.solve.request_view(messages, body_chars)
        self.assertEqual(json.dumps(messages), stored)  # the stored history is untouched
        self.assertEqual(view[3]["content"], "h" * 300 + "\n...[older output shortened: 1000 characters]...\n"
                         + "t" * 200)
        self.assertEqual(view[5]["content"], "short")  # short: kept, only its old reminder dropped
        self.assertEqual(view[6:], messages[6:])  # steps 3-7: the last 5, in full
        self.assertEqual([m for m in view if m["role"] != "tool"], [m for m in messages if m["role"] != "tool"])
        five = messages[:12]  # 5 steps: nothing to shorten
        self.assertIs(self.solve.request_view(five, body_chars), five)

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
        self.throttle = 0  # 4_15: answer this many next requests with HTTP 429 before serving again
        self.throttled = 0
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
                if house.throttle > 0:  # 4_15: a rate limit, as the House route sent in some runs
                    house.throttle -= 1
                    house.throttled += 1
                    self.send(429, {"status": 429, "title": "Too Many Requests"})
                    return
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

    def run_agent(self, replies, refuse=None, throttle=0) -> FakeHouse:
        house = FakeHouse(replies, refuse)
        house.throttle = throttle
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
        self.assertIn('edit("solve.py", old_string, new_string, run=true)', system)
        self.assertEqual([t["function"]["name"] for t in house.bodies[0]["tools"]],
                         ["write", "append_file", "edit", "run_file", "stateful_python_code_exec", "read", "grep",
                          "load_helpers", "finish"])  # AGENT_SKILLS=none: no load_skill; 4_8: trained names
        props = {t["function"]["name"]: list(t["function"]["parameters"]["properties"])
                 for t in house.bodies[0]["tools"]}
        self.assertEqual(props["edit"], ["file_path", "old_string", "new_string", "replace_all", "run"])
        self.assertEqual(props["grep"], ["file_path", "pattern", "context"])
        self.assertEqual(props["finish"], ["message"])
        self.assertEqual(props["stateful_python_code_exec"], ["code"])
        second = house.bodies[1]["messages"]
        self.assertEqual(second[-2]["role"], "assistant")  # the native history: the call, then its result
        self.assertEqual(second[-2]["tool_calls"][0]["function"]["name"], "write_file")
        self.assertEqual(json.loads(second[-2]["tool_calls"][0]["function"]["arguments"])["path"], "solve.py")
        self.assertEqual((second[-1]["role"], second[-1]["tool_call_id"]), ("tool", "call_1_0"))
        self.assertIn("--- output of solve.py ---\n(2, 2)", second[-1]["content"])
        self.assertRegex(second[-1]["content"], r"Steps left: 24 of 25; about \d+ s left\.\n</system-reminder>$")
        self.assertIn("[smol] tool write_file solve.py ok; run ok", house.log)
        self.assertIn("[smol] tool final_answer - ok", house.log)
        self.assertIn("[smol] requests used: 2; elapsed", house.log)

    def test_a_reply_without_a_call_adds_no_user_message(self) -> None:  # 4_9; 6_9: text mode after a cut
        cut = {"calls": [], "content": "", "finish": "length"}
        house = self.run_agent(lambda n: [self.write_solve(), cut, cut, FINISH][min(n, 4) - 1])
        for body in house.bodies[1:]:
            self.assertEqual([m["role"] for m in body["messages"]].count("user"), 1)  # only the task message
        third, fourth = house.bodies[2]["messages"], house.bodies[3]["messages"]
        self.assertEqual(len(third), len(house.bodies[1]["messages"]))  # the cut reply is not kept
        self.assertEqual(third[-1]["role"], "tool")
        self.assertIn("Reply now WITHOUT a tool call", third[-1]["content"])
        self.assertIn("--- output of solve.py ---", third[-1]["content"])  # the result itself is kept
        self.assertEqual(fourth[-1]["content"].count("<system-reminder>"), 1)  # replaced, not stacked

    def test_calls_in_the_trained_format_work(self) -> None:  # 4_8
        first = [("write", {"file_path": "solve.py", "content": "x = 3\nprint(x * 2)\n"})]
        second = [("edit", {"file_path": "solve.py", "old_string": "x = 3", "new_string": "x = 4"}),
                  ("grep", {"file_path": "solve.py", "pattern": "print"})]
        house = self.run_agent(lambda n: [first, second, [("finish", {"message": "done"})]][min(n, 3) - 1])
        self.assertEqual(len(house.bodies), 3)
        results = [m["content"] for m in house.bodies[2]["messages"][-2:]]
        self.assertIn("--- output of solve.py ---\n8", results[0])
        self.assertIn("contain 'print'", results[1])
        sent = house.bodies[2]["messages"][-3]["tool_calls"]
        self.assertEqual([c["function"]["name"] for c in sent], ["edit", "grep"])  # history keeps the sent names
        self.assertIn("[smol] tool edit_file solve.py ok; run ok", house.log)
        self.assertIn("[smol] tool final_answer - ok", house.log)

    def test_an_overwrite_replaces_the_script(self) -> None:  # 4_5: as in 4_3, overwrites are allowed
        house = self.run_agent(lambda n: [self.write_solve(), self.write_solve(factor=5), FINISH][min(n, 3) - 1])
        result = last(house.bodies[2])["content"]
        self.assertIn("wrote solve.py (6 lines, replacing its 6 lines)", result)
        self.assertEqual((self.out / "results.csv").read_text(encoding="utf-8").splitlines()[1], "a,7.5")  # factor 5

    def test_an_overwrite_after_a_failed_run_replaces_the_script(self) -> None:
        broken = [("write_file", {"path": "solve.py", "content": "raise SystemExit(3)\n", "run": True})]
        house = self.run_agent(lambda n: [broken, self.write_solve(factor=5), FINISH][min(n, 3) - 1])
        self.assertIn("wrote solve.py (6 lines, replacing its 1 lines)", last(house.bodies[2])["content"])
        self.assertEqual((self.out / "results.csv").read_text(encoding="utf-8").splitlines()[1], "a,7.5")

    def test_cut_replies_switch_to_text_mode_until_a_call_goes_through(self) -> None:  # 6_9 (was 4_4's withhold)
        def reply(n):
            if n in (2, 3):
                return {"calls": [], "content": "", "finish": "length"}  # a cut call, as the route returns it
            return [self.write_solve(), None, None, [("run_file", {"path": "solve.py"})], FINISH][min(n, 5) - 1]
        house = self.run_agent(reply)
        self.assertNotIn("tool_choice", house.bodies[1])
        self.assertEqual(house.bodies[2].get("tool_choice"), "none")  # after one cut: text mode
        self.assertEqual(house.bodies[3].get("tool_choice"), "none")  # a text-mode reply cut with no code: still
        self.assertNotIn("tool_choice", house.bodies[4])  # a call went through: tools again
        self.assertIn("note: reply cut at the token limit; the next request asks for plain text", house.log)

    def test_a_text_mode_code_block_is_appended_and_run(self) -> None:  # 6_9
        write = [("write_file", {"path": "solve.py", "content": "x = 20\n"})]
        lost = {"calls": [], "content": "", "finish": "length"}
        block = {"content": "Here is the rest.\n```python\nprint(x + 22)\n```\n", "finish": "stop"}
        house = self.run_agent(lambda n: [write, lost, block, FINISH][min(n, 4) - 1])
        self.assertEqual((self.work / "solve.py").read_text(encoding="utf-8"), "x = 20\nprint(x + 22)\n")
        msgs = house.bodies[3]["messages"]
        self.assertEqual(msgs[-2]["role"], "assistant")
        self.assertEqual(msgs[-1]["role"], "user")
        self.assertIn("42", msgs[-1]["content"])  # it ran
        self.assertIn("Tools are available again", msgs[-1]["content"])
        self.assertNotIn("tool_choice", house.bodies[3])
        self.assertIn("text mode: 1 lines via append_file to solve.py", house.log)

    def test_a_cut_text_block_keeps_its_complete_lines_and_asks_for_the_rest(self) -> None:  # 6_9
        write = [("write_file", {"path": "solve.py", "content": "x = 1\n"})]
        lost = {"calls": [], "content": "", "finish": "length"}
        cut_block = {"content": "```python\ny = 2\nz = [1,\n2", "finish": "length"}
        house = self.run_agent(lambda n: [write, lost, cut_block, FINISH][min(n, 4) - 1])
        self.assertEqual((self.work / "solve.py").read_text(encoding="utf-8"), "x = 1\ny = 2\nz = [1,\n")  # 6_10
        note = last(house.bodies[3])["content"]
        self.assertIn("its 2 complete lines were added to solve.py (now 3 lines; it ends inside an open block", note)
        self.assertIn("not run yet), ending with:\ny = 2\nz = [1,\n", note)  # 7_16: the last 2 lines
        self.assertIn("starts by repeating those last lines exactly", note)
        self.assertNotIn("Run each section", note)
        self.assertEqual(house.bodies[3].get("tool_choice"), "none")  # still text mode

    def test_a_continuation_that_repeats_the_last_lines_is_joined_once(self) -> None:  # 7_16
        write = [("write_file", {"path": "solve.py", "content": "x = 1\n"})]
        lost = {"calls": [], "content": "", "finish": "length"}
        part1 = {"content": "```python\nrows = {\n    'alpha_first': 1,\n    'beta_second': 2,\n    'ga", "finish": "length"}
        part2 = {"content": "```python\n    'alpha_first': 1,\n    'beta_second': 2,\n    'gamma_third': 3,\n}\n"
                            "print(sorted(rows))\n```", "finish": "stop"}
        house = self.run_agent(lambda n: [write, lost, part1, part2, FINISH][min(n, 5) - 1])
        self.assertEqual((self.work / "solve.py").read_text(encoding="utf-8"),
                         "x = 1\nrows = {\n    'alpha_first': 1,\n    'beta_second': 2,\n    'gamma_third': 3,\n}\n"
                         "print(sorted(rows))\n")
        self.assertIn("text mode: 2 repeated line(s) at the join dropped", house.log)
        self.assertIn("alpha_first", last(house.bodies[4])["content"])  # it ran

    def test_drop_overlap_needs_a_real_line(self) -> None:  # 7_16
        self.assertEqual(self.solve.drop_overlap("    )\nz = 3\n", "f(\n    1,\n    )\n"), ("    )\nz = 3\n", 0))
        self.assertEqual(self.solve.drop_overlap("y = compute(x)\nz = 3\n", "y = compute(x)\n\n"), ("z = 3\n", 1))
        self.assertEqual(self.solve.drop_overlap("z = 3\n", "y = compute(x)\n"), ("z = 3\n", 0))

    def test_text_mode_takes_code_without_a_fence(self) -> None:  # 6_9: r69 lost 20 such replies
        write = [("write_file", {"path": "solve.py", "content": "x = 20\n"})]
        lost = {"calls": [], "content": "", "finish": "length"}
        for content in ("Next part:\n\nimport math\nprint(x + 22)\n",
                        '<tool_call>\n<function=append_file>\n<parameter=content>\nimport math\nprint(x + 22)\n'
                        '</parameter>\n</function>\n</tool_call>',
                        '{"name": "append_file", "arguments": {"path": "solve.py", "content": "import math\\n'
                        'print(x + 22)\\n"}}'):
            with self.subTest(content=content[:20]):
                house = self.run_agent(lambda n: [write, lost, {"content": content, "finish": "stop"}, FINISH][
                    min(n, 4) - 1])
                self.assertEqual((self.work / "solve.py").read_text(encoding="utf-8"),
                                 "x = 20\nimport math\nprint(x + 22)\n")
                self.assertIn("42", last(house.bodies[3])["content"])

    def test_a_long_block_cut_inside_a_function_is_kept_whole_and_continued(self) -> None:  # 6_10
        write = [("write_file", {"path": "solve.py", "content": "x = 1\n"})]
        lost = {"calls": [], "content": "", "finish": "length"}
        body = "".join(f"    a += {i % 3}  # step {i:04d} of the long loop body\n" for i in range(300))
        cut_block = {"content": "```python\ndef f():\n    a = 0\n" + body + "    a +", "finish": "length"}
        rest = {"content": "```python\n    return a\nprint('total', f())\n```", "finish": "stop"}
        house = self.run_agent(lambda n: [write, lost, cut_block, rest, FINISH][min(n, 5) - 1])
        self.assertGreater(len(cut_block["content"]), 8000)
        script = (self.work / "solve.py").read_text(encoding="utf-8")
        self.assertEqual(script.count("of the long loop body"), 300)  # nothing trimmed
        self.assertIn("text mode: 302 lines via append_file to solve.py; the reply was cut", house.log)
        self.assertIn("text mode: 2 lines via append_file to solve.py", house.log)
        self.assertIn("total 300", last(house.bodies[4])["content"])  # run once, when the block closed

    def test_a_code_block_in_a_reply_without_a_call_is_used(self) -> None:  # 7_12 (r76 form4)
        code = "".join(f"v{i} = {i}\n" for i in range(9)) + "print('sum', sum([v0, v1, v2, v3, v4, v5, v6, v7, v8]))\n"
        block = {"content": "Here is the script:\n```python\n" + code + "```\n", "finish": "stop"}
        house = self.run_agent(lambda n: [block, FINISH][min(n, 2) - 1])
        self.assertEqual((self.work / "solve.py").read_text(encoding="utf-8"), code)
        self.assertIn("sum 36", last(house.bodies[1])["content"])
        self.assertIn("note: a reply without a tool call carries a code block", house.log)
        self.assertNotIn("without a tool call: stopping", house.log)

    def test_deep_reasoning_on_the_plan_and_after_the_same_error(self) -> None:  # 7_11
        def kw(body):
            return body.get("chat_template_kwargs") or body.get("extra_body", {}).get("chat_template_kwargs") or {}

        def budget(body):
            return body.get("reasoning_budget") or body.get("extra_body", {}).get("reasoning_budget")

        bad = [("write_file", {"path": "solve.py", "content": "x = {1, 2}\nprint(x[0])\n"})]
        again = [("edit_file", {"path": "solve.py", "old_text": "print(x[0])", "new_text": "print(x[1])"})]
        house = self.run_agent(lambda n: [bad, again, FINISH][min(n, 3) - 1])
        self.assertTrue(kw(house.bodies[0]).get("low_effort"))  # 7_13: no deep plan turn
        self.assertEqual(budget(house.bodies[0]), 800)
        self.assertTrue(kw(house.bodies[1]).get("low_effort"))  # an ordinary turn
        self.assertEqual(budget(house.bodies[1]), 800)
        self.assertNotIn("low_effort", kw(house.bodies[2]))  # after the same TypeError again
        self.assertNotIn("deep reasoning: plan", house.log)
        self.assertIn("request 3 (deep reasoning: same error)", house.log)

    def test_text_mode_goes_to_the_main_script_not_a_scratch_one(self) -> None:  # 6_10 (r70 swap-curve)
        write = [("write_file", {"path": "solve.py", "content": "x = 20\n"})]
        scratch = [("write_file", {"path": "test_check.py", "content": "print('scratch')\n"})]
        lost = {"calls": [], "content": "", "finish": "length"}
        block = {"content": "```python\nprint(x + 22)\n```", "finish": "stop"}
        house = self.run_agent(lambda n: [write, scratch, lost, block, FINISH][min(n, 5) - 1])
        self.assertIn("send the next part of solve.py", last(house.bodies[3])["content"])
        self.assertEqual((self.work / "solve.py").read_text(encoding="utf-8"), "x = 20\nprint(x + 22)\n")
        self.assertEqual((self.work / "test_check.py").read_text(encoding="utf-8"), "print('scratch')\n")

    def test_a_text_block_that_starts_over_replaces_the_script(self) -> None:  # 6_9
        write = [("write_file", {"path": "solve.py", "content": "import math\ndef f():\n    return 1\nprint(f()\n"})]
        lost = {"calls": [], "content": "", "finish": "length"}
        block = {"content": "```python\nimport math\ndef f():\n    return 2\nprint(f() + 40)\n```", "finish": "stop"}
        house = self.run_agent(lambda n: [write, lost, block, FINISH][min(n, 4) - 1])
        self.assertEqual((self.work / "solve.py").read_text(encoding="utf-8"),
                         "import math\ndef f():\n    return 2\nprint(f() + 40)\n")
        self.assertIn("text mode: 4 lines via write_file to solve.py", house.log)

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
        self.assertIn("ERROR: ValueError: edit: could not find the old text", last(house.bodies[2])["content"])
        self.assertIn("[smol] tool edit_file broken.py error (ValueError)", house.log)

    def test_sections_and_several_calls_in_one_reply_run_in_order(self) -> None:
        reply = [("write_file", {"path": "two.py", "content": "x = 1\n"}),
                 ("append_file", {"path": "two.py", "content": "print(x + 1)\n", "run": True}),
                 ("read_file", {"path": "two.py"})]
        house = self.run_agent(lambda n: reply if n == 1 else FINISH)
        messages = house.bodies[1]["messages"]
        self.assertEqual([m["role"] for m in messages[-4:]], ["assistant", "tool", "tool", "tool"])
        self.assertIn("wrote two.py", messages[-3]["content"])
        self.assertIn("--- output of two.py ---\n(only the new lines 2-2 ran; the variables from the earlier lines were kept)\n2", messages[-2]["content"])
        # 4_3: every line of two.py came from the model's own calls, so the read points there instead
        self.assertIn("two.py is unchanged since your own write and append_file calls: its 2 lines",
                      messages[-1]["content"])
        self.assertNotIn("    2  print(x + 1)", messages[-1]["content"])
        self.assertIn("pointed to the model's own calls", house.log)
        self.assertIn("<system-reminder>", messages[-1]["content"])  # the reminder only after the last result
        self.assertNotIn("<system-reminder>", messages[-2]["content"])

    def test_final_answer_next_to_other_calls(self) -> None:
        house = self.run_agent(lambda n: self.write_solve() + FINISH)
        self.assertEqual(len(house.bodies), 1)
        self.assertTrue((self.out / "results.csv").exists())

    def test_the_request_cap_holds_at_25(self) -> None:
        house = self.run_agent(lambda n: [("run_file", {"path": "missing.py"})])
        self.assertEqual(len(house.bodies), self.solve.MAX_REQUESTS)
        self.assertEqual(self.solve.MAX_REQUESTS, 25)  # 6_8: the Final admits 25
        self.assertIn("Steps left: 1 of 25;", last(house.bodies[-1])["content"])
        # 4_3: the budget notes, once each, and the finish phase's short tool list in the last three requests
        texts = [last(body)["content"] for body in house.bodies]
        for left, words in ((12, "Half of your requests"), (6, "6 requests left"), (3, "3 requests left"),
                            (1, "This is your last request")):
            hits = [k for k, text in enumerate(texts) if words in text]
            self.assertEqual(hits, [self.solve.MAX_REQUESTS - left], words)  # after request 24 - left
        names = [[t["function"]["name"] for t in body["tools"]] for body in house.bodies]
        self.assertIn("read", names[-4])
        for tools in names[-3:]:
            self.assertEqual(tools, ["write", "append_file", "edit", "run_file", "finish"])
        self.assertIn("[smol] requests used: 25;", house.log)

    def test_the_reasoning_settings_are_in_the_request_body(self) -> None:
        house = self.run_agent(lambda n: self.write_solve() if n == 1 else FINISH)
        body = house.bodies[1]  # 7_11: an ordinary turn (the first request is the deep-reasoning plan)
        self.assertEqual((body["max_tokens"], body["chat_template_kwargs"], body["reasoning_budget"]),
                         (4000, {"low_effort": True, "reasoning_budget": 800}, 800))
        self.assertEqual((body["temperature"], body["top_p"]), (1.0, 0.95))
        for absent in ("tool_choice", "stop", "continue_final_message", "add_generation_prompt", "seed"):
            self.assertNotIn(absent, body)
        self.assertEqual(house.bodies[0]["chat_template_kwargs"], {"low_effort": True, "reasoning_budget": 800})  # 7_13
        os.environ.update(AGENT_REASONING_BUDGET="0", AGENT_LOW_EFFORT="0", AGENT_DEEP_REASONING_BUDGET="0")
        try:
            house = self.run_agent(lambda n: FINISH)
        finally:
            for name in ("AGENT_REASONING_BUDGET", "AGENT_LOW_EFFORT", "AGENT_DEEP_REASONING_BUDGET"):
                os.environ.pop(name)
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

    def test_a_cut_reply_that_lost_its_call_says_so_and_asks_for_smaller_parts(self) -> None:  # 6_9: text mode
        lost = {"calls": [], "content": "", "finish": "length"}  # what the House route returns for a cut call
        house = self.run_agent(lambda n: [lost, FINISH][min(n, 2) - 1])
        note = last(house.bodies[1])["content"]
        self.assertIn("its tool call was lost: nothing was written", note)
        self.assertIn("Reply now WITHOUT a tool call", note)
        self.assertIn("ONE ```python block", note)
        self.assertEqual(house.bodies[1].get("tool_choice"), "none")
        self.assertEqual(house.bodies[1].get("chat_template_kwargs") or
                         house.bodies[1].get("extra_body", {}).get("chat_template_kwargs"),
                         {"enable_thinking": False})
        self.assertNotIn("tool_choice", house.bodies[0])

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
        self.assertIn("write has no field mode; its fields are content, file_path, run", result)
        self.assertIn("use append_file", result)
        self.assertEqual((self.work / "notes.txt").read_text(encoding="utf-8"), "keep\n")  # untouched

    def test_missing_fields_get_a_precise_message_and_are_logged(self) -> None:
        call = [("edit_file", {"path": "solve.py", "new_text": "x = 2\n"})]
        house = self.run_agent(lambda n: [call, FINISH][min(n, 2) - 1])
        result = house.bodies[1]["messages"][-1]["content"]
        self.assertIn("edit takes (file_path, old_string, new_string", result)
        self.assertIn("it received (file_path, new_string)", result)
        self.assertIn("bad arguments: got file_path, new_string", house.log)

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
        add = [("write_file", {"path": "solve.py", "content": "x = 1\n", "run": False})]
        house = self.run_agent(lambda n: [add, FINISH][min(n, 2) - 1])
        self.assertIn("Not run yet. Run each section as you add it", house.bodies[1]["messages"][-1]["content"])
        self.assertIn("[smol] tool write_file: run=false given", house.log)

    def test_a_script_runs_after_each_change_by_default(self) -> None:  # 4_4
        add = [("write_file", {"path": "solve.py", "content": "print(6 * 7)\n"}),
               ("append_file", {"path": "solve.py", "content": "print('more')\n"}),
               ("write_file", {"path": "notes.txt", "content": "a"})]
        house = self.run_agent(lambda n: [add, FINISH][min(n, 2) - 1])
        results = [m["content"] for m in house.bodies[1]["messages"][-3:]]
        self.assertIn("--- output of solve.py ---\n42", results[0])
        self.assertIn("(only the new lines 2-2 ran; the variables from the earlier lines were kept)\nmore", results[1])
        self.assertNotIn("run=true ignored", results[2])
        self.assertIn("[smol] tool write_file solve.py ok; run ok", house.log)

    def test_a_run_that_saves_none_of_the_named_files_is_told_once(self) -> None:
        (self.task / "instruction.md").write_text(
            "Compute.\n\n## Required Output Files\n| `results.json` | values |\n| `table.csv` | rows |\n",
            encoding="utf-8")
        compute = [("write_file", {"path": "solve.py", "content": "x = 2\nprint(x * 3)\n", "run": True})]
        more = [("append_file", {"path": "solve.py", "content": "print(x + 1)\n", "run": True})]
        house = self.run_agent(lambda n: [compute, more, FINISH, FINISH][min(n, 4) - 1])
        first = last(house.bodies[1])["content"]
        self.assertIn("none of the 2 files named in the task is saved yet (results.json, table.csv). Save "
                      "results.json first, in the section that computes it, then the others as you go.", first)
        self.assertNotIn("none of the 2 files", last(house.bodies[2])["content"])  # once only

    def test_missing_named_files_are_pointed_out_once_when_few_requests_remain(self) -> None:
        (self.task / "instruction.md").write_text(
            "Compute.\n\n## Outputs\n| `results.json` | values |\n", encoding="utf-8")
        look = [("python", {"code": "print(1)"})]
        house = self.run_agent(lambda n: look if n < 21 else FINISH)
        told = [i for i, b in enumerate(house.bodies) if "Few requests are left" in last(b)["content"]]
        self.assertEqual(len(told), 1)  # once
        self.assertIn("1 of 1 files named in the task are still not saved: results.json", last(house.bodies[told[0]])["content"])
        self.assertGreaterEqual(told[0], 15)  # only near the end (9 or fewer requests left, 5_1)

    def test_a_reading_streak_is_pointed_out(self) -> None:  # 5_5
        (self.task / "instruction.md").write_text(
            "Compute.\n\n## Outputs\n| `results.json` | values |\n", encoding="utf-8")
        look = [("python", {"code": "print(1)"})]
        build = [("write_file", {"path": "solve.py", "content": "print(2)\n"})]
        house = self.run_agent(lambda n: build if n == 8 else (FINISH if n > 12 else look))
        told = [i for i, b in enumerate(house.bodies) if "[Reading]" in last(b)["content"]]
        self.assertEqual(told, [5])  # after the 5th reading step only; the write at step 8 resets the streak
        self.assertIn("5 steps in a row only read", last(house.bodies[5])["content"])

    def test_a_rescue_note_lists_kept_variables_near_the_end(self) -> None:  # 4_14
        (self.task / "instruction.md").write_text(
            "Compute.\n\n## Outputs\n| `results.json` | values |\n", encoding="utf-8")
        build = [("write_file", {"path": "solve.py", "content": "monthly = [1.5, 2.5]\nprint(len(monthly))\n"})]
        save = [("append_file", {"path": "solve.py", "content":
                 f"import json\njson.dump({{'total': sum(monthly)}}, open(r'{self.out}/results.json', 'w'))\n"})]
        look = [("python", {"code": "print(1)"})]
        house = self.run_agent(lambda n: build if n == 1 else (save if n == 23 else (FINISH if n > 23 else look)))
        told = [i for i, b in enumerate(house.bodies) if "[Rescue]" in last(b)["content"]]
        self.assertEqual(len(told), 1)  # once
        self.assertGreaterEqual(told[0], 19)  # 5 or fewer requests left (5_1)
        self.assertIn("monthly (list of 2)", last(house.bodies[told[0]])["content"])
        self.assertEqual(json.loads((self.out / "results.json").read_text(encoding="utf-8")), {"total": 4.0})
        self.assertIn("(only the new lines 3-4 ran", last(house.bodies[23])["content"])

    def test_a_rate_limited_request_is_retried(self) -> None:  # 4_15
        waits = self.solve.RETRY_WAITS
        self.solve.RETRY_WAITS = (0, 0, 0)
        try:
            house = self.run_agent(lambda n: self.write_solve() if n == 1 else FINISH, throttle=2)
        finally:
            self.solve.RETRY_WAITS = waits
        self.assertEqual(house.throttled, 2)
        self.assertEqual(len(house.bodies), 2)  # both requests served after the retries
        self.assertIn("transient error (RateLimitError", house.log)
        self.assertIn("[smol] requests used: 2;", house.log)  # refused requests do not count
        self.assertTrue((self.out / "results.csv").exists())

    def test_a_long_rate_limit_still_ends_the_run(self) -> None:  # 4_15
        waits = self.solve.RETRY_WAITS
        self.solve.RETRY_WAITS = (0, 0, 0)
        try:
            house = self.run_agent(lambda n: FINISH, throttle=10)
        finally:
            self.solve.RETRY_WAITS = waits
        self.assertEqual(house.throttled, 4)  # the first try and three retries
        self.assertIn("stopped: RateLimitError", house.log)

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
        self.assertTrue(held.startswith("Not finished: the saved outputs do not match what the task states:\n"
                                        "- 1 of 2 files named in the task are not saved yet: summary.json"))
        self.assertIn('then call finish("done").', held)
        self.assertIn("Output check by the harness: 2 file(s) saved; all open", last(house.bodies[4])["content"])
        self.assertIn("[smol] final_answer held back (1 of 2):", house.log)  # 6_2: up to two holds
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
            "Your write call was cut at the output limit; its first 3 complete lines were saved to solve.py. "
            "Continue with append_file(\"solve.py\", ...), starting from the line after: print(x, len(y)); "
            "then run it."))
        self.assertNotIn("output limit, so its tool call", result)  # no cut note: the result says what happened
        self.assertNotIn("--- output of", result)  # nothing ran
        self.assertIn("(only the new lines 4-4 ran; the variables from the earlier lines were kept)\ndone", last(house.bodies[2])["content"])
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
        self.assertNotIn("Error", results[1]["content"])  # 4_5: the notebook may rewrite a script too

    # --- version 4_1 ---

    def test_search_file_is_a_tool(self) -> None:
        call = [("write_file", {"path": "s.py", "content": "a = 1\nb = a + 1\nprint(b)\n"}),
                ("search_file", {"path": "s.py", "query": "a + 1", "context": 0})]  # query: an alias of text
        house = self.run_agent(lambda n: [call, FINISH][min(n, 2) - 1])
        result = last(house.bodies[1])["content"]
        self.assertTrue(result.startswith("1 line(s) of s.py (3 lines) contain 'a + 1'; matching lines are marked "
                                          ">:\n    2> b = a + 1"))
        self.assertIn("[smol] tool search_file s.py ok", house.log)

    def test_the_missing_files_notes_follow_the_tasks_order(self) -> None:
        (self.task / "instruction.md").write_text(
            "Compute.\n\n## Outputs\n| `zeta.json` | first |\n| `alpha.csv` | second |\n", encoding="utf-8")
        look = [("write_file", {"path": "s.py", "content": "print(1)\n", "run": True})]
        house = self.run_agent(lambda n: look if n < 21 else FINISH)
        self.assertIn("none of the 2 files named in the task is saved yet (zeta.json, alpha.csv). Save zeta.json "
                      "first", last(house.bodies[1])["content"])
        late = [last(b)["content"] for b in house.bodies if "Few requests are left" in last(b)["content"]]
        self.assertEqual(len(late), 1)
        self.assertIn("2 of 2 files named in the task are still not saved: zeta.json, alpha.csv. Save zeta.json first, "
                      "in the section that computes it, then the others; save what you have now.", late[0])

    def test_the_output_check_reports_json_keys_that_differ_from_the_example(self) -> None:
        (self.task / "instruction.md").write_text(
            "Save `/app/output/vols.json`:\n```json\n{\"by_tenor\": {\"1\": <float>, \"5\": <float>}}\n```\n",
            encoding="utf-8")
        code = ("import json\n"
                f"json.dump({{'by_tenor': {{str(float(t)): 0.2 for t in (1, 5)}}}}, open(r'{self.out.as_posix()}/vols.json', 'w'))\n")
        house = self.run_agent(lambda n: [[("write_file", {"path": "s.py", "content": code, "run": True})],
                                          FINISH, FINISH][min(n, 3) - 1])
        self.assertIn("Output check by the harness (fix these in your code and save again):\n- vols.json.by_tenor: "
                      "key(s) of the task's example missing: '1', '5'; saved key(s) not in the example: '1.0', '5.0' "
                      "(use the example's key names)", last(house.bodies[1])["content"])
        self.assertEqual(len(house.bodies), 2)  # not a reason to hold final_answer: the file opens

    def test_older_tool_results_are_shortened_in_each_request(self) -> None:
        os.environ["AGENT_PRELOAD"] = "helpers:risk"
        steps = [[("python", {"code": f"print('S{n}-' + 'x' * 1000 + '-END{n}')"})] for n in range(1, 9)]
        house = self.run_agent(lambda n: steps[n - 1] if n <= 8 else FINISH)
        sent = house.bodies[8]["messages"]  # request 9: after 8 steps
        tools_sent = [m for m in sent if m["role"] == "tool"]
        self.assertEqual(len(tools_sent), 8)
        for k, message in enumerate(tools_sent, 1):
            if k <= 8 - self.solve.KEEP_FULL_STEPS:  # steps 1-3: shortened, without their reminder
                self.assertIn(f"S{k}-xxx", message["content"])
                self.assertIn(f"-END{k}", message["content"])
                self.assertIn("...[older output shortened: 508 characters]...", message["content"])
                self.assertNotIn("<system-reminder>", message["content"])
            else:  # the last 5 steps: in full
                self.assertIn("x" * 1000, message["content"])
                self.assertTrue(message["content"].endswith("</system-reminder>"))
        self.assertIn("LOADED (full text, not cut):", tools_sent[0]["content"])  # the loaded text stays in full
        self.assertIn("=== HELPERS risk ===", tools_sent[0]["content"])
        loaded_then = house.bodies[1]["messages"][-1]["content"]
        loaded_text = loaded_then[loaded_then.index("\n\nLOADED"):loaded_then.rindex("\n\n<system-reminder>")]
        self.assertIn(loaded_text, tools_sent[0]["content"])
        self.assertEqual(sent[:2], house.bodies[0]["messages"][:2])  # system and task messages unchanged
        self.assertEqual([m for m in sent if m["role"] == "assistant"][:4],  # assistant messages and calls unchanged
                         [m for m in house.bodies[4]["messages"] if m["role"] == "assistant"])
        self.assertIn("x" * 1000, house.bodies[3]["messages"][3]["content"])  # earlier requests: full
        self.assertEqual(house.bodies[5]["messages"][3]["content"], house.bodies[1]["messages"][3]["content"])
        self.assertNotEqual(house.bodies[6]["messages"][3]["content"], house.bodies[1]["messages"][3]["content"])

    def test_a_lost_call_note_states_the_script_being_built(self) -> None:  # 6_9: the text-mode note
        write = [("write_file", {"path": "solve.py", "content": "import json\nx = 1\nprint(x)\n"})]
        lost = {"calls": [], "content": "", "finish": "length"}
        house = self.run_agent(lambda n: [write, lost, FINISH][min(n, 3) - 1])
        note = last(house.bodies[2])["content"]
        self.assertIn("send the next part of solve.py as plain text in ONE ```python block", note)
        self.assertIn("The harness appends it to solve.py and runs it", note)
        self.assertIn("solve.py has 3 lines, ending with:\nx = 1\nprint(x)\nStart your block by repeating", note)

    def test_missing_environment_makes_no_model_call(self) -> None:
        os.environ.pop("MODEL_TOKEN")
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(self.solve.main(["solve", "--task-dir", str(self.task), "--out", str(self.out)]), 0)
        self.assertEqual(list(self.out.iterdir()), [])


if __name__ == "__main__":
    unittest.main()


class TestOutputNamesAndExamples(unittest.TestCase):
    """4_3: output names in subheadings, and JSON examples with masked digits (from the 02-vs-04 train review)."""

    def test_names_in_subheadings_of_an_output_section(self) -> None:
        text = ("## Output Files\n\nSave all results to the output directory.\n\n### File 1: `approximations.csv`\n"
                "Columns: a, b\n\n### File 2: `summary.json`\n\n## Notes\n- see `other.csv`\n")
        self.assertEqual(support.named_outputs(text), ["approximations.csv", "summary.json"])
        text = "## Method\n\n### Output: `true_values.json`\nx\n\n### Output: `estimates.csv`\n"
        self.assertEqual(support.named_outputs(text), ["true_values.json", "estimates.csv"])

    def test_a_masked_digit_example_is_compared(self) -> None:
        text = ('## Output: `/app/output/results.json`\n```json\n{\n  "zero_rates": {"1": 0.0XXXXXX, "2": '
                '0.0XXXXXX, ...}\n}\n```\n')
        with tempfile.TemporaryDirectory() as tmp:
            out = pathlib.Path(tmp)
            (out / "results.json").write_text('{"zero_rates": {"1.0": 0.04, "2.0": 0.05}}', encoding="utf-8")
            problems = support.output_problems(out, text)
            self.assertTrue(any("'1', '2'" in p and "'1.0'" in p for p in problems), problems)
            (out / "results.json").write_text('{"zero_rates": {"1": 0.04, "2": 0.05}}', encoding="utf-8")
            self.assertEqual(support.output_problems(out, text), [])


class TestHelperMonitoring(unittest.TestCase):
    """4_4: the log says which helpers the scripts import and which helper a failed run stopped in."""

    def test_helpers_used_reads_the_scripts_imports(self) -> None:
        import solve
        with tempfile.TemporaryDirectory() as tmp:
            work = pathlib.Path(tmp)
            (work / "solve.py").write_text("from helpers.options import bs_price, implied_vol\n"
                                           "from helpers.risk import (var_historical,\n    es_historical)\n",
                                           encoding="utf-8")
            (work / "other.py").write_text("import numpy as np\n", encoding="utf-8")
            self.assertEqual(solve.helpers_used(work), "options.bs_price, options.implied_vol, "
                                                       "risk.es_historical, risk.var_historical")
            self.assertEqual(solve.helpers_used(work / "missing"), "")

    def test_a_failed_run_inside_a_helper_is_logged(self) -> None:
        import solve
        exc = RuntimeError('solve.py failed:\n  File "/tmp/t1_work/solve.py", line 3, in <module>\n'
                           '  File "/agent/helpers/options.py", line 88, in bs_price\n    d1 = x\n'
                           "ValueError: sigma must be positive")
        lines = []
        original, solve.log = solve.log, lines.append
        try:
            solve.log_helper_error(exc)
            solve.log_helper_error(RuntimeError('File "/tmp/t1_work/solve.py", line 3\nNameError: x'))
        finally:
            solve.log = original
        self.assertEqual(lines, ["helper error: options.bs_price: ValueError: sigma must be positive"])



class TestRunsEndInTime(unittest.TestCase):
    """4_6: a script run is cut short so that it ends before the watchdog."""

    def test_the_run_limit_shrinks_near_the_end(self) -> None:
        import solve
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            (root / "task").mkdir()
            work = root / "work"
            work.mkdir()
            toolset = solve.Toolset(root / "task", work, solve.Library())
            (work / "slow.py").write_text("import time\ntime.sleep(30)\n", encoding="utf-8")
            start = solve.PROCESS_START
            try:
                left = 8  # seconds the run may take
                solve.PROCESS_START = (time.monotonic() - solve.HARD_UNIT_SEC + solve.WATCHDOG_MARGIN_SEC
                                       + solve.RUN_RESERVE_SEC + left)
                began = time.monotonic()
                with self.assertRaises(TimeoutError):
                    toolset.fns["run_file"]("slow.py")
                self.assertLess(time.monotonic() - began, 20)
                solve.PROCESS_START = time.monotonic() - solve.HARD_UNIT_SEC  # no time at all
                with self.assertRaises(TimeoutError) as caught:
                    toolset.fns["run_file"]("slow.py")
                self.assertIn("too little time is left", str(caught.exception))
            finally:
                solve.PROCESS_START = start

class TestVersion49(unittest.TestCase):
    """4_9: re-indented edits, where a timed-out script was, helper cards with return values."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = pathlib.Path(self.tmp.name)
        (self.root / "task").mkdir()
        self.fns = tools.make_tools(self.root / "task", self.root, 4)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_an_edit_at_a_drifted_indent_is_shifted_into_place(self) -> None:
        (self.root / "a.py").write_text("def f(x):\n    if x:\n        y = 1\n        return y\n    return 0\n",
                                        encoding="utf-8")
        result = self.fns["edit_file"]("a.py", "if x:\n    y = 1\n    return y", "if x:\n    y = 2\n    return y + 1")
        self.assertIn("matched apart from indentation", result)
        self.assertEqual((self.root / "a.py").read_text(encoding="utf-8"),
                         "def f(x):\n    if x:\n        y = 2\n        return y + 1\n    return 0\n")
        (self.root / "b.py").write_text("x = 1\nif x:\n    x = 2\nif x:\n    x = 2\n", encoding="utf-8")
        with self.assertRaises(ValueError):  # two places match apart from indentation: not guessed
            self.fns["edit_file"]("b.py", "x = 2", "x = 3")

    def test_a_timeout_says_where_the_script_was(self) -> None:
        (self.root / "slow.py").write_text("print('start')\ndef work():\n    while True:\n        sum(range(100))\n"
                                           "work()\n", encoding="utf-8")
        with self.assertRaises(TimeoutError) as caught:
            self.fns["run_file"]("slow.py")
        message = str(caught.exception)
        if os.name == "posix":
            self.assertIn("It was running (innermost first): slow.py line 4 in work; slow.py line 5 in <module>",
                          message)
            self.assertIn("Its last printed lines:\nstart", message)

    def test_helper_cards_show_returns_and_fx_roles(self) -> None:
        import helpers
        fixed = helpers.index("fixed_income")
        self.assertIn("Returns (times, cashflows, accrued)", fixed)
        self.assertIn("Returns (maturities, zero_rates, dfs)", fixed)
        self.assertIn("r_for is the EUR (base) rate", helpers.index("fx"))

    def test_a_short_bill_is_one_payment(self) -> None:
        from helpers import fixed_income as fi
        _, z, dfs = fi.bootstrap_par_curve_gaps([0.25, 0.5, 1, 2], [0.05, 0.051, 0.052, 0.05], 2)
        self.assertAlmostEqual(dfs[0], 1 / (1 + 0.05 * 0.25), places=14)
        with self.assertRaises(ValueError):
            fi.bootstrap_par_curve_gaps([0.5, 0.75, 1.5], [0.05, 0.05, 0.05], 2)  # 0.75 is off the grid


class TestReadsOfOwnScripts(unittest.TestCase):
    """4_3: a read of a script whose every line the model sent itself points to its calls, once per file state."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        root = pathlib.Path(self.tmp.name)
        (root / "task").mkdir()
        self.fns = tools.make_tools(root / "task", root, 30)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_read_after_write_points_once_then_reads(self) -> None:
        self.fns["write_file"]("a.py", "def f():\n    return 1\n")
        first = self.fns["read_file"]("a.py")
        self.assertIn("a.py is unchanged since your own write_file call: its 2 lines", first)
        self.assertIn("Outline: f (line 1)", first)
        self.assertIn("    1  def f():", self.fns["read_file"]("a.py"))  # the same call again reads it

    def test_read_with_an_offset_or_after_an_edit_reads(self) -> None:
        self.fns["write_file"]("a.py", "x = 1\ny = 2\n")
        self.assertIn("    2  y = 2", self.fns["read_file"]("a.py", offset=1))
        self.fns["edit_file"]("a.py", "y = 2", "y = 3")
        self.assertIn("    2  y = 3", self.fns["read_file"]("a.py"))

    def test_a_file_changed_outside_the_tools_is_read(self) -> None:
        self.fns["write_file"]("a.py", "x = 1\n")
        with open(pathlib.Path(self.tmp.name) / "a.py", "a", encoding="utf-8") as fh:
            fh.write("z = 2\n")
        self.assertIn("    2  z = 2", self.fns["read_file"]("a.py"))
        self.fns["append_file"]("a.py", "w = 3\n")  # appended to a text the model does not hold whole
        self.assertIn("    3  w = 3", self.fns["read_file"]("a.py"))

    def test_outline_lists_definitions_and_the_main_block(self) -> None:
        text = "import x\n\ndef a():\n    pass\n\nclass B:\n    def m(self):\n        pass\n\nif __name__ == '__main__':\n    a()\n"
        self.assertEqual(tools.outline(text), ". Outline: a (line 3), B (line 6), main block (line 10)")
        self.assertEqual(tools.outline("x = 1\n"), "")
