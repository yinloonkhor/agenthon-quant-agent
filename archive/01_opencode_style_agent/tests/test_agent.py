"""Offline tests for the Track 1 agent. No network and no model: a scripted fake model drives the real loop.

Run from the repo root:   python -m unittest discover -s agent/tests -v
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import pathlib
import sys
import tempfile
import time
import tomllib
import unittest

AGENT_DIR = pathlib.Path(__file__).resolve().parents[1]
ROOT = next(p for p in pathlib.Path(__file__).resolve().parents if (p / "units").is_dir())
sys.path.insert(0, str(AGENT_DIR))
import agent  # noqa: E402

UNIT = ROOT / "units" / "t1-zero-coupon-bootstrapping"  # its instruction.md carries a canary, which the agent must hide
CANARY = tomllib.loads((UNIT / "card.toml").read_text(encoding="utf-8"))["contamination"]["canary_guid"].lower()


def nat(name: str, **kw: object) -> dict:
    return {"name": name, "args": {k: str(v) for k, v in kw.items()}}


def tmp() -> pathlib.Path:
    return pathlib.Path(tempfile.mkdtemp())


class Session:
    """One scripted run of agent.solve with a fake model."""

    def __init__(self, steps: list[tuple[str, list[dict], str]], rest: tuple[str, list[dict], str] | None = None) -> None:
        self.work, self.out, self.trace = tmp(), tmp(), tmp() / "trace"
        self.history: list[list[dict]] = []
        self._steps = iter(steps)
        self._rest = rest
        self.code = 'import json\njson.dump({"a": 1.0}, open(r"%s/results.json", "w"))' % self.out

    def _fake(self, messages: list[dict], seed: int) -> tuple:
        self.history.append(list(messages))
        try:
            content, calls, finish = next(self._steps)
        except StopIteration:
            if self._rest is None:
                raise AssertionError("the agent asked for more replies than were scripted")
            content, calls, finish = self._rest
        calls = [dict(c, args=dict(c["args"], content=self.code)) if c["args"].get("content") == "CODE" else c for c in calls]
        return content, calls, finish, 50, 0.1

    @property
    def sent(self) -> list[str]:
        return [h[-1]["content"] for h in self.history]

    def run(self) -> "Session":
        os.environ.update(MODEL_ENDPOINT="http://x", MODEL_TOKEN="t", MODEL_NAME="m",
                          AGENT_WORKDIR=str(self.work), AGENT_TRACE_DIR=str(self.trace))
        original = agent.chat
        agent.chat = self._fake
        try:
            with contextlib.redirect_stderr(io.StringIO()):
                agent.solve(str(UNIT), str(self.out))
        finally:
            agent.chat = original
        trace_file = self.trace / "trace.jsonl"
        self.events = [json.loads(line) for line in trace_file.read_text(encoding="utf-8").splitlines()] if trace_file.exists() else []
        return self

    @property
    def end(self) -> dict:
        return self.events[-1]


WRITE_RUN = [nat("write", filePath="m.py", content="CODE"), nat("bash", command="python m.py")]
ECHO = ("", [nat("bash", command="echo more")], "tool_calls")


class Base(unittest.TestCase):
    def setUp(self) -> None:
        self.work, self.out = tmp(), tmp()
        self.env = agent.Env(UNIT, self.out, self.work)
        os.environ["AGENT_TRACE_DIR"] = str(tmp() / "t")
        agent.trace_init()

    def call(self, name: str, **kw: object) -> str:
        return agent.run_call(self.env, agent.normalize(nat(name, **kw)), 100)

    def put(self, name: str, text: str) -> pathlib.Path:
        """A file the model has already read (as if it had been seen), so edit and write accept it."""
        path = self.work / name
        path.write_text(text, encoding="utf-8")
        self.call("read", filePath=name)
        return path


class TestParser(unittest.TestCase):
    def test_calls_and_attributes(self) -> None:
        text = ("<tool_call>\n<function=write>\n<parameter=filePath>\na.py\n</parameter>\n<parameter=content>\n"
                "x = 1\nprint(x)\n</parameter>\n</function>\n</tool_call>\n<tool_call>\n<function=bash>\n"
                "<parameter=command>\npython a.py\n</parameter>\n<parameter=timeout>\n30\n</parameter>\n</function>\n</tool_call>")
        calls, truncated = agent.parse_calls(text)
        self.assertEqual([c["name"] for c in calls], ["write", "bash"])
        self.assertEqual(calls[0]["args"], {"filePath": "a.py", "content": "x = 1\nprint(x)"})
        self.assertEqual(calls[1]["args"]["timeout"], "30")
        self.assertFalse(truncated)

    def test_code_containing_markup_survives(self) -> None:
        code = 'import re\nx = "<b>bold</b>"\nprint(re.findall(r"<(.*?)>", x))'
        text = f"<tool_call>\n<function=write>\n<parameter=filePath>\nm.py\n</parameter>\n<parameter=content>\n{code}\n</parameter>\n</function>\n</tool_call>"
        self.assertEqual(agent.parse_calls(text)[0][0]["args"]["content"], code)

    def test_truncated_call_is_detected(self) -> None:
        text = "<function=bash>\n<parameter=command>\nls\n</parameter>\n</function>\n<function=write>\n<parameter=filePath>\nbig.py\n</parameter>\n<parameter=content>\nx=1"
        calls, truncated = agent.parse_calls(text)
        self.assertEqual(len(calls), 1)
        self.assertTrue(truncated)

    def test_names_and_parameter_aliases_are_repaired(self) -> None:
        c = agent.normalize({"name": "Edit", "args": {"path": "a.py", "old_text": "x", "new_string": "y", "replace_all": "true"}})
        self.assertEqual(c, {"name": "edit", "args": {"filePath": "a.py", "oldString": "x", "newString": "y", "replaceAll": "true"}})

    def test_invalid_calls_come_back_as_results(self) -> None:
        self.assertIn("Unknown tool: done. Available tools: read, write, edit, bash", agent.validate(agent.normalize(nat("done"))))
        msg = agent.validate(agent.normalize(nat("edit", filePath="a.py")))
        self.assertIn("missing required parameter oldString, newString", msg)
        self.assertIsNone(agent.validate(agent.normalize(nat("bash", command="ls"))))

    def test_four_tools_in_the_prompt(self) -> None:
        self.assertEqual(agent.TOOL_NAMES, ["read", "write", "edit", "bash"])
        for name in agent.TOOL_NAMES:
            self.assertIn(f"<name>{name}</name>", agent.SYSTEM)


class TestTools(Base):
    def test_read_directory_and_numbered_lines_with_continuation(self) -> None:
        (self.work / "f.py").write_text("\n".join(f"line{i}" for i in range(1, 11)), encoding="utf-8")
        self.assertIn("f.py", self.call("read", filePath="."))
        shown = self.call("read", filePath="f.py", offset=4, limit=2)
        self.assertIn("4: line4\n5: line5", shown)
        self.assertIn("Showing lines 4-5 of 10. Use offset=6 to continue.", shown)
        self.assertIn("End of file - total 10 lines", self.call("read", filePath="f.py"))
        self.assertIn("File not found", self.call("read", filePath="nope.py"))

    def test_write_requires_a_read_of_an_existing_file(self) -> None:
        self.assertIn("Wrote", self.call("write", filePath="a.py", content="x = 1"))
        self.assertIn("Overwrote", self.call("write", filePath="a.py", content="x = 2"))  # the model wrote it, so it knows it
        (self.work / "b.py").write_text("y = 1\n", encoding="utf-8")  # made by a script, never read
        self.assertIn("You must read file", self.call("write", filePath="b.py", content="y = 2"))
        self.call("read", filePath="b.py")
        self.assertIn("Overwrote", self.call("write", filePath="b.py", content="y = 2"))

    def test_a_file_changed_behind_the_models_back_must_be_read_again(self) -> None:
        path = self.put("a.py", "x = 1\n")
        os.utime(path, ns=(1, 1))  # a script touched it after the read
        self.assertIn("has been modified since it was last read", self.call("edit", filePath="a.py", oldString="x = 1", newString="x = 2"))
        self.call("read", filePath="a.py")
        self.assertEqual(self.call("edit", filePath="a.py", oldString="x = 1", newString="x = 2"), "Edit applied successfully.")

    def test_syntax_errors_are_not_saved(self) -> None:
        self.assertIn("syntax error", self.call("write", filePath="bad.py", content="def f(:\n    pass"))
        self.assertFalse((self.work / "bad.py").exists())
        path = self.put("ok.py", "def f():\n    return 1\n")
        r = self.call("edit", filePath="ok.py", oldString="    return 1", newString="    return (1")
        self.assertIn("would leave a syntax error", r)
        self.assertEqual(path.read_text(encoding="utf-8"), "def f():\n    return 1\n")
        self.assertIn("Wrote", self.call("write", filePath="notes.txt", content="def f(:"))  # only Python is checked

    def test_edit_exact_unique_and_errors(self) -> None:
        path = self.put("f.py", "a = 1\nb = 2\nb = 2\n")
        self.assertEqual(self.call("edit", filePath="f.py", oldString="a = 1", newString="a = 9"), "Edit applied successfully.")
        self.assertIn("Found multiple matches", self.call("edit", filePath="f.py", oldString="b = 2", newString="b = 3"))
        self.assertIn("Could not find oldString", self.call("edit", filePath="f.py", oldString="zzz", newString="x"))
        self.assertIn("identical", self.call("edit", filePath="f.py", oldString="a = 9", newString="a = 9"))
        self.assertEqual(self.call("edit", filePath="f.py", oldString="b = 2", newString="b = 3", replaceAll="true"), "Edit applied successfully.")
        self.assertEqual(path.read_text(encoding="utf-8"), "a = 9\nb = 3\nb = 3\n")
        self.assertIn("File not found", self.call("edit", filePath="missing.py", oldString="a", newString="b"))

    def test_edit_tolerates_indentation_and_whitespace_drift(self) -> None:
        path = self.put("f.py", "def f(x):\n    if x:\n        y = x  +  1\n        return y\n    return 0\n")
        # indentation lost by the model
        self.call("edit", filePath="f.py", oldString="y = x  +  1\nreturn y", newString="        y = x + 2\n        return y")
        self.assertIn("y = x + 2", path.read_text(encoding="utf-8"))
        self.assertNotIn("y = x  +  1", path.read_text(encoding="utf-8"))
        # extra spaces inside the line
        self.call("edit", filePath="f.py", oldString="    return 0", newString="    return -1")
        self.assertIn("return -1", path.read_text(encoding="utf-8"))

    def test_edit_block_anchor_and_boundary_replacers(self) -> None:
        text = "def g():\n    a = 1\n    b = 2\n    c = 3\n    return a + b + c\n"
        # first and last lines match, the middle was misremembered
        new = agent.replace_text(text, "def g():\n    a = 1\n    b = 20\n    c = 3\n    return a + b + c", "def g():\n    return 6", False)
        self.assertEqual(new, "def g():\n    return 6\n")
        self.assertEqual(agent.replace_text("x = 1\n", "\nx = 1\n\n", "x = 2", False), "x = 2\n")  # trimmed boundary

    def test_a_fuzzy_match_much_larger_than_the_search_is_refused(self) -> None:
        body = "\n".join(f"    line{i} = {i}" for i in range(80))
        text = f"def g():\n{body}\n    return 0\n"
        with self.assertRaises(agent.ToolError):
            agent.replace_text(text, "def g():\n    nothing = 0\n    return 0", "pass", False)

    def test_blocked_and_outside_paths(self) -> None:
        for path in (f"{UNIT}/card.toml", f"{UNIT}/manifest.json", f"{UNIT}/checks/test_outputs.py"):
            self.assertIn("Refused", self.call("read", filePath=path))
            self.assertIn("Refused", self.call("edit", filePath=path, oldString="a", newString="b"))
        self.assertIn("Refused", self.call("read", filePath="/etc/passwd"))
        self.assertIn("Refused", self.call("write", filePath=f"{UNIT}/new.txt", content="x"))  # inputs are read-only

    def test_blocked_command_matching_is_precise(self) -> None:
        blocked = ["cat /input/card.toml", "ls /input/checks", "cat checks/test_outputs.py", "cat manifest.json"]
        allowed = ["echo all checks passed", "python run_checks.py", "grep -r pre_checks .", "cat /input/instruction.md"]
        self.assertTrue(all(agent.blocked(c) for c in blocked))
        self.assertFalse(any(agent.blocked(c) for c in allowed))

    def test_bash_exit_codes_timeout_and_empty_output(self) -> None:
        self.assertEqual(self.call("bash", command="true"), "(no output)")
        failed = self.call("bash", command="echo oops; exit 3")
        self.assertTrue(failed.startswith("oops") and failed.endswith("[exit code 3]"))
        self.assertIn("too slow", agent.tool_bash(self.env, {"command": "sleep 20", "timeout": "10"}, 100))

    def test_undefined_names_found_and_clean_code_left_alone(self) -> None:
        found = lambda src: [n for _, n in agent.undefined_names(src)]  # noqa: E731
        self.assertEqual(found("import math\nx = math.pi\ny = missing + x\n"), ["missing"])
        self.assertEqual(found("def f():\n    return later()\n\ndef later():\n    return 1\n"), [])  # defined further down
        self.assertEqual(found("def f():\n    return nowhere(1)\n"), ["nowhere"])
        self.assertEqual(found("g = 0\ndef f():\n    global g\n    g = 1\n    global h\n    h = 2\n"), [])
        self.assertEqual(found("class A:\n    k = 1\n    def m(self):\n        return [i * self.k for i in range(3)]\n"), [])
        self.assertEqual(found("try:\n    pass\nexcept ValueError as e:\n    print(e)\nwith open('x') as fh:\n    pass\n"), [])
        self.assertEqual(found("from os import *\nprint(whatever)\n"), [])  # star import: stay silent
        self.assertEqual(found("globals()['k'] = 1\nprint(k)\n"), [])  # dynamic definitions: stay silent
        self.assertEqual(found("def f(:\n"), [])  # syntax errors are reported elsewhere

    def test_undefined_name_check_has_no_false_alarms_on_real_code(self) -> None:
        import sysconfig
        lib = pathlib.Path(sysconfig.get_paths()["stdlib"])
        files = [lib / n for n in ("json/decoder.py", "textwrap.py", "csv.py", "argparse.py", "dataclasses.py", "functools.py",
                                   "statistics.py", "subprocess.py", "enum.py", "fractions.py", "random.py", "difflib.py",
                                   "inspect.py", "ast.py")]
        files += [AGENT_DIR / "agent.py", AGENT_DIR / "skill_ab.py", pathlib.Path(__file__)]
        for f in files:
            if f.exists():
                self.assertEqual(agent.undefined_names(f.read_text(encoding="utf-8", errors="replace")), [], f.name)

    def test_write_and_edit_report_diagnostics_but_still_save(self) -> None:
        result = self.call("write", filePath="u.py", content="import math\nprint(math.pi, undefined_thing)")
        self.assertTrue(result.startswith("Wrote"))
        self.assertIn("undefined name 'undefined_thing'", result)
        self.assertIn('<diagnostics file="', result)
        self.assertTrue((self.work / "u.py").exists())
        self.assertNotIn("diagnostics", self.call("write", filePath="clean.py", content="print(1)"))
        self.call("read", filePath="u.py")
        edited = self.call("edit", filePath="u.py", oldString="undefined_thing", newString="other_missing")
        self.assertIn("Edit applied successfully.", edited)
        self.assertIn("undefined name 'other_missing'", edited)

    def test_shell_scripts_are_checked(self) -> None:
        self.assertIn("syntax error", self.call("write", filePath="run.sh", content="if true; then\necho hi\n"))
        self.assertFalse((self.work / "run.sh").exists())
        self.assertTrue(self.call("write", filePath="ok.sh", content="echo hi").startswith("Wrote"))
        marker = self.work / "ran.txt"
        refused = self.call("bash", command=f"touch {marker}; echo 'unterminated")
        self.assertIn("Not run: the command has a shell syntax error", refused)
        self.assertFalse(marker.exists())  # the broken command never ran

    def test_scripts_made_by_a_command_are_checked_too(self) -> None:
        made = self.call("bash", command="printf 'print(not_defined_here)\\n' > gen.py && echo made")
        self.assertIn("made", made)
        self.assertIn("undefined name 'not_defined_here'", made)
        self.assertNotIn("diagnostics", self.call("bash", command="echo nothing changed"))
        self.assertNotIn("diagnostics", self.call("bash", command="printf 'x = 1\\n' > fine.py"))

    def test_output_files_are_checked_after_a_command_changes_them(self) -> None:
        bad_json = self.call("bash", command="printf '{\"a\": NaN, \"b\": 1}' > $OUT/r.json")
        self.assertIn("Output check", bad_json)
        self.assertIn("r.json: contains NaN", bad_json)
        broken = self.call("bash", command="printf '{\"a\": ' > $OUT/r.json")
        self.assertIn("cannot be read", broken)
        csv_text = self.call("bash", command="printf 'a,b\n1,2\n3\n4,nan\n' > $OUT/t.csv")
        self.assertIn("different numbers of fields", csv_text)
        self.assertIn("NaN or infinite", csv_text)
        fixed = self.call("bash", command="printf '{\"a\": 1.5}' > $OUT/r.json && printf 'a,b\n1,2\n' > $OUT/t.csv")
        self.assertNotIn("Output check", fixed)
        self.assertNotIn("Output check", self.call("bash", command="echo no change to the deliverables"))

    def test_inline_tracebacks_get_a_hint_and_file_tracebacks_do_not(self) -> None:
        inline = self.call("bash", command='python -c "print(undefined_name)"')
        self.assertIn("NameError", inline)
        self.assertIn("this code ran inline", inline)
        piped = self.call("bash", command="echo 'print(zzz)' | python -")
        self.assertIn("this code ran inline", piped)
        (self.work / "check.py").write_text("print(undefined_name)\n", encoding="utf-8")
        scripted = self.call("bash", command="python check.py")
        self.assertIn("print(undefined_name)", scripted)  # for a file, Python shows the source line itself
        self.assertNotIn("this code ran inline", scripted)
        self.assertNotIn("this code ran inline", self.call("bash", command="echo ok"))

    def test_edit_is_preferred_over_new_files_in_tool_text_and_prompt(self) -> None:
        defs = {name: desc for name, desc, _ in agent.TOOL_DEFS}
        self.assertIn("ALWAYS prefer editing existing files", defs["edit"])
        self.assertIn("ALWAYS prefer editing existing files", defs["write"])
        self.assertIn("NEVER write a new file to hold a fix", defs["write"])

    def test_inline_hint_only_when_no_script_file_is_in_the_traceback(self) -> None:
        inline = 'Traceback (most recent call last):\n  File "<string>", line 4, in <module>\nNameError: x'
        self.assertTrue(agent.inline_only_trace(inline))
        with_library = ('Traceback (most recent call last):\n  File "<string>", line 16, in <module>\n'
                        '  File "/usr/local/lib/python3.13/site-packages/pandas/core/ops/array_ops.py", line 131, in f\nTypeError: x')
        self.assertTrue(agent.inline_only_trace(with_library))  # library frames do not count
        with_script = ('Traceback (most recent call last):\n  File "<string>", line 3, in <module>\n'
                       '  File "/tmp/t1_work/solve_fd.py", line 121, in vega\nRecursionError: x')
        self.assertFalse(agent.inline_only_trace(with_script))
        self.assertFalse(agent.inline_only_trace('Traceback:\n  File "solve.py", line 3, in <module>\nValueError: x'))
        self.assertFalse(agent.inline_only_trace("no traceback at all"))

    def test_a_failing_command_that_reads_a_clashing_column_as_an_attribute_gets_a_note(self) -> None:
        self.env.clash_cols = {"T", "size"}
        failing = self.call("bash", command="python -c \"row = {'T': 1.0}; print(row.T)\"")
        self.assertIn("`row.T` reads a pandas attribute, not your column `T`", failing)
        self.assertIn("row['T']", failing)
        (self.work / "calc.py").write_text("def f(rec):\n    return rec.size * 2\n\nf({'size': 3})\n", encoding="utf-8")
        scripted = self.call("bash", command="python calc.py")
        self.assertIn("`rec.size` reads a pandas attribute", scripted)  # found inside the script named in the traceback
        self.env.clash_cols = set()
        self.assertNotIn("pandas attribute", self.call("bash", command="python calc.py"))
        self.env.clash_cols = {"T"}
        self.assertNotIn("pandas attribute", self.call("bash", command="python -c \"print(undefined_name)\""))  # unrelated failure

    def test_reading_a_task_parquet_returns_a_pointer_not_the_preview_again(self) -> None:
        task = tmp()
        (task / "instruction.md").write_text("x", encoding="utf-8")
        (task / "d.parquet").write_bytes(b"PAR1 not really")
        env = agent.Env(task, self.out, self.work)
        pointer = agent.run_call(env, agent.normalize(nat("read", filePath=str(task / "d.parquet"))), 100)
        self.assertIn("already in the first message", pointer)
        self.assertIn("pandas.read_parquet", pointer)
        self.assertNotIn("parquet shape", pointer)
        (self.out / "mine.parquet").write_bytes(b"PAR1 not really")  # the model's own parquet is still previewed
        mine = agent.run_call(env, agent.normalize(nat("read", filePath=str(self.out / "mine.parquet"))), 100)
        self.assertNotIn("already in the first message", mine)

    def test_inline_code_guidance_lives_in_the_bash_tool_text(self) -> None:
        bash = next(desc for name, desc, _ in agent.TOOL_DEFS if name == "bash")
        self.assertIn("Do NOT run code inline with python -c", bash)
        self.assertIn("check.py", bash)

    def test_long_output_keeps_head_and_tail_and_saves_the_rest(self) -> None:
        result = self.call("bash", command="python -c \"print('H' * 4000); print('M' * 20000); print('T' * 4000)\"")
        self.assertLess(len(result), agent.OUTPUT_CHARS + 400)
        self.assertTrue(result.startswith("H" * 100) and result.rstrip().endswith("T" * 100))
        self.assertIn("characters elided", result)
        saved = list((self.work / ".outputs").glob("*.txt"))
        self.assertEqual(len(saved), 1)
        self.assertIn("M" * 1000, saved[0].read_text(encoding="utf-8"))

    def test_results_never_carry_the_canary(self) -> None:
        agent.CANARY_GUIDS.clear()
        agent.load_canary(UNIT)
        shown = self.call("read", filePath=str(UNIT / "instruction.md"))
        self.assertNotIn(CANARY, shown.lower())
        self.assertNotIn(CANARY, self.call("bash", command=f"cat {UNIT}/instruction.md").lower())


class TestSkills(unittest.TestCase):
    def test_no_skill_is_dropped_for_any_unit_and_no_canary(self) -> None:
        sizes = []
        for unit in sorted(p for p in (ROOT / "units").iterdir() if p.is_dir()):
            agent.CANARY_GUIDS.clear()
            agent.load_canary(unit)
            instruction = agent.scrub((unit / "instruction.md").read_text(encoding="utf-8"))
            buf = io.StringIO()
            with contextlib.redirect_stderr(buf):
                notes, used = agent.load_skills(instruction)
            self.assertNotIn("WARNING", buf.getvalue(), unit.name)
            self.assertIn("spec-compliance", used)
            self.assertNotIn("canary", notes.lower())
            sizes.append(len(notes))
        self.assertLess(max(sizes), agent.SKILLS_MAX_CHARS)

    def test_skills_do_not_mention_files_or_tools_the_harness_lacks(self) -> None:
        for path in agent.SKILLS_DIR.rglob("*.md"):
            body = path.read_text(encoding="utf-8")
            for stale in ("requirements.md", "call done", "start_line"):
                self.assertNotIn(stale, body, f"{path.name}: {stale}")

    def test_general_debugging_and_first_principles_playbooks_are_always_loaded(self) -> None:
        agent.CANARY_GUIDS.clear()
        os.environ.pop("AGENT_SKILLS", None)
        with contextlib.redirect_stderr(io.StringIO()):
            notes, used = agent.load_skills("Compute something unrelated to any domain keyword.")
        self.assertIn("numerical-verification", used)
        self.assertIn("Search the whole script for the same pattern", notes)
        self.assertIn("Build a numerical scheme from first principles", notes)
        self.assertIn("Never clamp, floor, round", notes)

    def test_write_tool_text_forbids_reasoning_in_comments(self) -> None:
        write = next(desc for name, desc, _ in agent.TOOL_DEFS if name == "write")
        self.assertIn("Never put reasoning, derivations or corrections in comments", write)

    def test_known_wrong_or_overstated_skill_claims_stay_out(self) -> None:
        text = chr(10).join(p.read_text(encoding="utf-8") for p in agent.SKILLS_DIR.rglob("*.md"))
        for stale in ("A longer maturity or a higher volatility raises a European option value", "Never write NaN into a saved file",
                      "is below its maturity", "Treat any hit as a bug", "gamma and vega positive."):
            self.assertNotIn(stale, text)
        for wanted in ("Never floor,\n  clip or perturb correct values", "negate the difference", "unless the task asks for missing values"):
            self.assertTrue(wanted in text, wanted)  # not assertIn: a failure would print every skill

    def test_method_choice_rule_lives_in_one_place(self) -> None:
        text = (agent.SKILLS_DIR / "spec-compliance" / "SKILL.md").read_text(encoding="utf-8")
        self.assertIn("Method choice", text)
        for path in agent.SKILLS_DIR.rglob("*.md"):
            body = path.read_text(encoding="utf-8")
            self.assertNotIn("Never replace it with another method", body, path.name)


class TestSkillSwitch(unittest.TestCase):
    def tearDown(self) -> None:
        os.environ.pop("AGENT_SKILLS", None)

    def test_arms_select_skills_by_hand(self) -> None:
        instruction = "Price a European option with Black-Scholes and report the Greeks delta gamma vega."
        for arm, expected in (("none", []), ("derivatives-pricing", ["derivatives-pricing"]),
                              ("spec-compliance+numerical-verification", ["numerical-verification", "spec-compliance"])):
            os.environ["AGENT_SKILLS"] = arm
            notes, used = agent.load_skills(instruction)
            self.assertEqual(sorted(used), sorted(expected), arm)
            self.assertEqual(bool(notes), bool(expected))
        os.environ["AGENT_SKILLS"] = "all"
        self.assertIn("spec-compliance", agent.load_skills(instruction)[1])


class TestSkillAB(unittest.TestCase):
    def setUp(self) -> None:
        sys.path.insert(0, str(AGENT_DIR))
        import skill_ab
        self.ab = skill_ab

    def test_test_split_is_never_run(self) -> None:
        with self.assertRaises(SystemExit):
            self.ab.pick_units("test")
        with self.assertRaises(SystemExit):
            self.ab.pick_units(self.ab.SPLITS["test"][0])
        self.assertEqual(self.ab.pick_units("valid"), self.ab.SPLITS["valid"])

    def test_summary_pairs_arms_and_flags_identical_units(self) -> None:
        rows = []
        for rep in range(3):
            rows += [{"unit": "u1", "arm": "none", "rep": rep, "reward": 0.0}, {"unit": "u1", "arm": "all", "rep": rep, "reward": 1.0},
                     {"unit": "u2", "arm": "none", "rep": rep, "reward": 1.0}, {"unit": "u2", "arm": "all", "rep": rep, "reward": 1.0},
                     {"unit": "u3", "arm": "none", "rep": rep, "reward": 1.0}, {"unit": "u3", "arm": "all", "rep": rep, "reward": 0.0}]
        text = self.ab.summarize(rows, ["none", "all"])
        self.assertIn("all vs none: mean pass-rate change +0.00 over 3 units", text)
        self.assertIn("1 are identical", text)
        self.assertIn("better: u1", text)
        self.assertIn("worse:  u3", text)


class TestChat(unittest.TestCase):
    class Resp:
        def __init__(self, payload: dict) -> None:
            self.b = json.dumps(payload).encode()

        def read(self) -> bytes:
            return self.b

        def __enter__(self) -> "TestChat.Resp":
            return self

        def __exit__(self, *a: object) -> bool:
            return False

    def setUp(self) -> None:
        os.environ.update(MODEL_ENDPOINT="http://x", MODEL_TOKEN="t", MODEL_NAME="m")
        for k in ("AGENT_THINKING", "AGENT_TEMPERATURE", "AGENT_FORCE_NONEMPTY"):
            os.environ.pop(k, None)
        self.captured: dict = {}
        self.original = agent.urllib.request.urlopen
        message = {"role": "assistant", "content": None, "reasoning_content": "thinking",
                   "tool_calls": [{"id": "1", "type": "function", "function": {
                       "name": "write", "arguments": json.dumps({"filePath": "a.py", "content": "print(1)"})}},
                       {"id": "2", "type": "function", "function": {"name": "bash", "arguments": json.dumps({"command": "ls", "timeout": 30})}}]}

        def fake(req, timeout=0):  # noqa: ANN001
            self.captured["body"] = json.loads(req.data)
            return self.Resp({"choices": [{"message": message, "finish_reason": "tool_calls"}], "usage": {"completion_tokens": 7}})

        agent.urllib.request.urlopen = fake

    def tearDown(self) -> None:
        agent.urllib.request.urlopen = self.original

    def test_server_parsed_calls_and_request_body(self) -> None:
        with contextlib.redirect_stderr(io.StringIO()):
            content, native, finish, tokens, _ = agent.chat([{"role": "user", "content": "hi"}], 0)
        self.assertEqual((content, finish, tokens), ("", "tool_calls", 7))
        self.assertEqual([c["name"] for c in native], ["write", "bash"])
        self.assertEqual(native[1]["args"]["timeout"], "30")
        body = self.captured["body"]
        self.assertNotIn("tools", body)  # the House route's handling of a tools field is undocumented
        self.assertEqual((body["temperature"], body["top_p"], body["max_tokens"]), (1.0, 0.95, 4000))
        self.assertEqual(body["chat_template_kwargs"], {"low_effort": True, "reasoning_budget": 1500})
        self.assertNotIn("force_nonempty_content", body["chat_template_kwargs"])

    def test_thinking_off_switch(self) -> None:
        os.environ["AGENT_THINKING"] = "0"
        try:
            with contextlib.redirect_stderr(io.StringIO()):
                agent.chat([{"role": "user", "content": "hi"}], 0)
        finally:
            os.environ.pop("AGENT_THINKING")
        self.assertEqual(self.captured["body"]["chat_template_kwargs"], {"enable_thinking": False})
        self.assertNotIn("reasoning_budget", self.captured["body"])


class TestLoop(unittest.TestCase):
    def test_a_reply_without_a_call_ends_the_run(self) -> None:
        s = Session([("", WRITE_RUN, "tool_calls"), ("All saved and checked.", [], "stop")]).run()
        self.assertEqual((s.end["reason"], s.end["call"]), ("finished", 2))
        self.assertEqual(json.loads((s.out / "results.json").read_text(encoding="utf-8"))["a"], 1.0)

    def test_stopping_with_an_empty_output_dir_is_sent_back_twice_then_accepted(self) -> None:
        s = Session([], rest=("I am done.", [], "stop")).run()
        self.assertEqual(len(s.history), 3)
        self.assertIn("output directory is still empty", s.sent[1])
        self.assertEqual(s.end["reason"], "finished")
        s = Session([("I am done.", [], "stop"), ("", WRITE_RUN, "tool_calls"), ("Done.", [], "stop")]).run()
        self.assertEqual((s.end["reason"], s.end["call"]), ("finished", 3))

    def test_bad_calls_are_answered_not_fatal(self) -> None:
        s = Session([("", [nat("done"), nat("edit", path="a.py")] + WRITE_RUN, "tool_calls"), ("ok", [], "stop")]).run()
        self.assertIn("Unknown tool: done", s.sent[1])
        self.assertIn("missing required parameter oldString, newString", s.sent[1])
        self.assertEqual(s.end["reason"], "finished")

    def test_done_signal_detection(self) -> None:
        signals = ["echo 'Task complete'", 'echo "Task completed successfully."', "echo Done", "echo 'Deliverables ready'",
                   "echo 'Task complete' && exit 0", "printf 'All done'", "echo All checks passed. Task finished"]
        for cmd in signals:
            self.assertTrue(agent.is_done_signal(cmd), cmd)
        not_signals = ["echo hello", "echo 'working on it'", "echo 'All checks passed.'", "echo 'tests passed'", "echo done && python m.py", "echo 'done' > results.txt",
                       'python -c "print(1)"', "echo $(cat results.json) done", "echo 'Task complete'; rm -rf out",
                       "echo 'a' ; echo 'done'", "ls -l /app/output", "echo done | tee log.txt", "cat done.txt",
                       "echo '" + "x" * 200 + " done'", "echo 'line one" + chr(10) + "line two done'"]
        for cmd in not_signals:
            self.assertFalse(agent.is_done_signal(cmd), cmd)

    def test_a_completion_echo_ends_the_run_once_output_exists(self) -> None:
        s = Session([("", WRITE_RUN, "tool_calls"), ("", [nat("bash", command="echo 'Task complete'")], "tool_calls")]).run()
        self.assertEqual((s.end["reason"], s.end["call"], len(s.history)), ("finished (completion message)", 2, 2))
        self.assertEqual(json.loads((s.out / "results.json").read_text(encoding="utf-8"))["a"], 1.0)

    def test_a_completion_echo_with_an_empty_output_dir_does_not_end_the_run(self) -> None:
        s = Session([("", [nat("bash", command="echo 'Task complete'")], "tool_calls"), ("", WRITE_RUN, "tool_calls"),
                     ("done", [], "stop")]).run()
        self.assertIn("output directory is still empty", s.sent[1])
        self.assertEqual(s.end["reason"], "finished")  # ended later, by a reply without a call

    def test_calls_before_a_completion_echo_still_run(self) -> None:
        s = Session([("", WRITE_RUN + [nat("bash", command="echo 'Task completed successfully.'")], "tool_calls")]).run()
        self.assertEqual((s.end["reason"], s.end["call"]), ("finished (completion message)", 1))
        self.assertTrue((s.out / "results.json").exists())

    def test_the_same_call_three_times_in_a_row_is_not_run_again(self) -> None:
        s = Session([("", WRITE_RUN, "tool_calls")], rest=ECHO).run()
        self.assertNotIn("same bash call", s.sent[3])  # second identical echo still runs
        self.assertIn("same bash call 3 times in a row", s.sent[4])  # the third is answered, not run
        tool_events = [e for e in s.events if e["event"] == "tool" and e["args"].get("command") == "echo more"]
        self.assertIn("same bash call", tool_events[2]["result"])

    def test_truncated_replies_get_different_notes(self) -> None:
        cut = "<function=write>\n<parameter=filePath>\nbig.py\n</parameter>\n<parameter=content>\nx=1"
        s = Session([("ramble " * 300, [], "length"), (cut, [], "length"), ("", WRITE_RUN, "tool_calls"), ("Done.", [], "stop")]).run()
        self.assertIn("ran out of output tokens while reasoning", s.sent[1])
        self.assertIn("cut off at the output limit", s.sent[2])

    def test_budget_footer_and_last_step_notice(self) -> None:
        s = Session([("", WRITE_RUN, "tool_calls")], rest=("", [nat("bash", command=f"echo {i}") for i in range(1)], "tool_calls")).run()
        self.assertRegex(s.sent[1], rf"\[requests used: 1 of {agent.MAX_CALLS}, elapsed \d+m\d\ds\]")
        self.assertNotIn("last request", s.sent[1])
        self.assertIn("This is your last request", s.sent[-1])
        self.assertEqual((s.end["reason"], len(s.history)), ("request budget used", agent.MAX_CALLS))

    def test_finish_nudge_only_when_output_exists_and_the_last_command_succeeded(self) -> None:
        nudge = "your last command succeeded"
        s = Session([("", WRITE_RUN, "tool_calls"), ("", [nat("bash", command="echo checking")], "tool_calls"), ("ok", [], "stop")]).run()
        self.assertNotIn(nudge, s.sent[1])  # that command produced the deliverables: nothing has checked them yet
        self.assertIn(nudge, s.sent[2])  # the next command left them alone, so it was a check
        s = Session([("", [nat("bash", command="echo hi")], "tool_calls"), ("ok", [], "stop"), ("ok", [], "stop"), ("ok", [], "stop")]).run()
        self.assertNotIn(nudge, s.sent[1])  # nothing in the output directory yet
        failing = [nat("write", filePath="m.py", content="CODE"), nat("bash", command="python m.py"), nat("bash", command="exit 3")]
        s = Session([("", failing, "tool_calls"), ("ok", [], "stop")]).run()
        self.assertNotIn(nudge, s.sent[1])  # the last command failed
        edit_last = WRITE_RUN + [nat("write", filePath="n.py", content="x = 1")]
        s = Session([("", edit_last, "tool_calls"), ("ok", [], "stop")]).run()
        self.assertNotIn(nudge, s.sent[1])  # code was written after the last run

    def test_last_request_tells_the_model_not_to_change_a_checked_output(self) -> None:
        self.assertIn("If your last check passed, do not change the deliverables", agent.LAST_STEP)
        self.assertIn("run the fix in this same reply".replace("run the fix", "also run the fix"), agent.LAST_STEP)

    def test_time_note_appears_after_the_soft_target(self) -> None:
        saved = agent.SOFT_TARGET_SEC
        agent.SOFT_TARGET_SEC = 0.0
        try:
            s = Session([("", WRITE_RUN, "tool_calls"), ("done", [], "stop")]).run()
        finally:
            agent.SOFT_TARGET_SEC = saved
        self.assertIn("Time is short", s.sent[1])

    def test_old_long_results_are_shortened_in_the_request_but_kept_in_history(self) -> None:
        long_read = [nat("bash", command="python -c \"print('x' * 5000)\"")]
        steps = [("", long_read + WRITE_RUN, "tool_calls")] + [("", [nat("bash", command=f"echo step{i}")], "tool_calls") for i in range(5)] + [("ok", [], "stop")]
        s = Session(steps).run()
        first_result = s.history[-1][3]["content"]  # shortened: more than KEEP_FULL_RESULTS results ago
        self.assertIn("older tool output shortened", first_result)
        self.assertLess(len(first_result), agent.TRIM_OVER)
        stored = json.loads((s.trace / "messages.json").read_text(encoding="utf-8"))
        self.assertNotIn("shortened", stored[3]["content"])

    def test_canary_never_reaches_the_model_or_the_trace(self) -> None:
        s = Session([("", [nat("read", filePath=str(UNIT / "instruction.md")), nat("bash", command=f"cat {UNIT}/instruction.md")] + WRITE_RUN, "tool_calls"),
                     ("Finished.", [], "stop")]).run()
        everything = "\n".join(s.sent) + json.dumps(s.history) + (s.trace / "trace.jsonl").read_text(encoding="utf-8")
        self.assertNotIn(CANARY, everything.lower())

    def test_trace_checkpoints_and_messages(self) -> None:
        v2 = nat("write", filePath="m.py", content="CODE")
        s = Session([("t", [nat("write", filePath="m.py", content="print('one')"), nat("bash", command="python m.py")], "tool_calls"),
                     ("", [v2, nat("bash", command="python m.py")], "tool_calls"), ("Finished.", [], "stop")]).run()
        kinds = {e["event"] for e in s.events}
        self.assertTrue({"start", "request", "reply", "tool", "end"} <= kinds)
        tools = [e for e in s.events if e["event"] == "tool"]
        self.assertEqual(tools[0]["args"]["content"], "print('one')")  # full arguments are stored
        files = sorted(p.name for p in (s.trace / "files").iterdir())
        self.assertEqual(len(files), 2)
        self.assertEqual((s.trace / "files" / files[0]).read_text(encoding="utf-8").strip(), "print('one')")  # overwritten version kept
        self.assertTrue((s.trace / "messages.json").exists())

    def test_unwritable_trace_dir_does_not_break_a_run(self) -> None:
        s = Session([("", WRITE_RUN, "tool_calls"), ("Finished.", [], "stop")])
        blocker = tmp() / "a_regular_file"
        blocker.write_text("x", encoding="utf-8")
        s.trace = blocker / "trace"  # a directory cannot be created under a regular file, on any platform
        s.run()
        self.assertEqual(json.loads((s.out / "results.json").read_text(encoding="utf-8"))["a"], 1.0)
        self.assertEqual(s.events, [])

    def test_missing_environment_makes_no_model_call(self) -> None:
        saved = {k: os.environ.pop(k) for k in ("MODEL_ENDPOINT", "MODEL_TOKEN", "MODEL_NAME") if k in os.environ}
        original = agent.chat
        agent.chat = lambda *a, **k: (_ for _ in ()).throw(AssertionError("no model call expected"))
        try:
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(agent.solve(str(UNIT), str(tmp())), 0)
        finally:
            agent.chat = original
            os.environ.update(saved)


class TestStrictCheck(unittest.TestCase):
    """The dev-only closed-form check that the exemplar's own checker is too weak to replace."""

    def setUp(self) -> None:
        try:
            import numpy  # noqa: F401
            import pandas  # noqa: F401
            import scipy  # noqa: F401
            import pyarrow  # noqa: F401
        except ImportError:
            self.skipTest("needs numpy, pandas, scipy and pyarrow (present in the sandbox image)")
        sys.path.insert(0, str(AGENT_DIR))
        import strict_check
        import pandas as pd

        self.sc, self.pd = strict_check, pd
        self.unit = tmp()
        (self.unit / "environment" / "data").mkdir(parents=True)
        self.inputs = pd.DataFrame({"option_id": ["a", "b", "c", "d"], "S": [100.0] * 4, "K": [90.0, 100.0, 110.0, 100.0],
                                    "T": [0.5, 0.25, 1.0, 0.05], "r": [0.03] * 4, "sigma": [0.2, 0.3, 0.25, 0.4],
                                    "option_type": ["call", "put", "call", "put"]})
        self.inputs.to_parquet(self.unit / "environment" / "data" / "options.parquet")
        self.out = tmp()

    def run_check(self, df) -> tuple[int, str]:
        df.to_parquet(self.out / "results.parquet")
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = self.sc.main(str(self.unit), str(self.out))
        return code, buf.getvalue()

    def test_exact_numeric_sign_flip_and_wrong_are_told_apart(self) -> None:
        ref = self.sc.reference(self.inputs)
        code, text = self.run_check(ref)
        self.assertEqual(code, 0)
        self.assertIn("STRICT PASS", text)
        self.assertEqual(text.count("EXACT"), 5)
        noisy = ref.copy()
        noisy["gamma"] = noisy["gamma"] * (1 + 1e-3)
        code, text = self.run_check(noisy)
        self.assertEqual(code, 0)
        self.assertIn("gamma  NUMERIC", text)
        flipped = ref.copy()
        flipped["theta"] = -flipped["theta"]
        code, text = self.run_check(flipped)
        self.assertEqual(code, 1)
        self.assertIn("theta  SIGN FLIP", text)
        wrong = ref.copy()
        wrong["vega"] = wrong["vega"] * 0.5
        code, text = self.run_check(wrong)
        self.assertEqual(code, 1)
        self.assertIn("vega   WRONG", text)

    def test_rows_in_another_order_are_matched_by_option_id(self) -> None:
        shuffled = self.sc.reference(self.inputs).iloc[::-1].reset_index(drop=True)
        code, text = self.run_check(shuffled)
        self.assertEqual(code, 0, text)


class TestPlanStyle(unittest.TestCase):
    """AGENT_STYLE=plan: an explicit finish tool, call-by-call rules, steps left, short results. Default unchanged."""

    def setUp(self) -> None:
        os.environ["AGENT_STYLE"] = "plan"

    def tearDown(self) -> None:
        os.environ.pop("AGENT_STYLE", None)

    def test_prompts(self) -> None:
        self.assertIn("<name>finish</name>", agent.SYSTEM_PLAN)
        self.assertIn("Call 1: inspect the inputs only", agent.SYSTEM_PLAN)
        self.assertIn("If the same error appears twice, change approach", agent.SYSTEM_PLAN)
        self.assertIn("call finish", agent.SYSTEM_PLAN)
        self.assertNotIn("<name>finish</name>", agent.SYSTEM)
        self.assertNotIn("Plan for your calls", agent.SYSTEM)

    def test_finish_ends_the_run_once_output_exists(self) -> None:
        s = Session([("", WRITE_RUN, "tool_calls"), ("", [nat("finish", message="done")], "tool_calls")]).run()
        self.assertEqual((s.end["reason"], s.end["call"]), ("finished (finish tool)", 2))
        self.assertTrue((s.out / "results.json").exists())
        self.assertIn("Plan for your calls", s.history[0][0]["content"])

    def test_finish_with_an_empty_output_dir_is_sent_back(self) -> None:
        s = Session([("", [nat("finish")], "tool_calls"), ("", WRITE_RUN, "tool_calls"), ("", [nat("finish")], "tool_calls")]).run()
        self.assertIn("output directory is still empty", s.sent[1])
        self.assertEqual((s.end["reason"], s.end["call"]), ("finished (finish tool)", 3))

    def test_footer_shows_steps_left_and_the_nudge_names_finish(self) -> None:
        s = Session([("", WRITE_RUN, "tool_calls"), ("", [nat("bash", command="echo checking")], "tool_calls"),
                     ("", [nat("finish")], "tool_calls")]).run()
        self.assertRegex(s.sent[1], rf"\[steps left: {agent.MAX_CALLS - 1}, elapsed \d+m\d\ds\]")
        self.assertIn("pass, call finish now", s.sent[2])
        self.assertNotIn("requests used", s.sent[1])

    def test_results_are_cut_to_the_shorter_limit(self) -> None:
        long_print = nat("bash", command="python -c \"print('x' * 6000)\"")
        s = Session([("", [long_print] + WRITE_RUN, "tool_calls"), ("", [nat("finish")], "tool_calls")]).run()
        first = s.sent[1].split("</tool_response>")[0]
        self.assertIn("characters elided", first)
        self.assertLess(len(first), agent.OUTPUT_CHARS_PLAN + 400)

    def test_default_style_is_unchanged(self) -> None:
        os.environ.pop("AGENT_STYLE", None)
        s = Session([("", WRITE_RUN + [nat("finish")], "tool_calls"), ("ok", [], "stop")]).run()
        self.assertIn("Unknown tool: finish", s.sent[1])
        self.assertIn("requests used: 1 of", s.sent[1])
        self.assertEqual(s.end["reason"], "finished")


class TestRobustness(Base):
    """Nothing a tool or the endpoint does may end the run: a failure costs one request, not the whole unit."""

    def test_binary_output_and_odd_bytes_do_not_crash_bash(self) -> None:
        result = self.call("bash", command="printf '\\xff\\xfe binary'")
        self.assertIn("binary", result)
        self.assertIn("�", result)

    def test_editing_a_file_that_is_not_utf8_is_refused_not_a_crash(self) -> None:
        path = self.work / "latin.py"
        path.write_bytes("x = 'café'\n".encode("latin-1"))
        self.call("read", filePath="latin.py")
        self.assertIn("is not UTF-8 text", self.call("edit", filePath="latin.py", oldString="x", newString="y"))

    def test_an_exception_inside_a_tool_becomes_a_tool_result(self) -> None:
        original = agent.tool_read
        agent.tool_read = lambda env, args: (_ for _ in ()).throw(RuntimeError("boom"))
        try:
            with contextlib.redirect_stderr(io.StringIO()):
                result = self.call("read", filePath="x")
        finally:
            agent.tool_read = original
        self.assertIn("The read tool failed (RuntimeError: boom)", result)

    def test_a_huge_csv_field_is_reported_not_raised(self) -> None:
        (self.out / "big.csv").write_text("a,b\n" + "x" * 200000 + ",1\n", encoding="utf-8")
        problems = agent.output_problems(self.out)
        self.assertTrue(any("big.csv: cannot be read" in m for m in problems), problems)

    @unittest.skipUnless(os.name == "posix", "process groups need a POSIX shell")
    def test_a_timed_out_command_leaves_nothing_running(self) -> None:
        late = self.out / "late.txt"
        started = time.monotonic()
        result = agent.tool_bash(self.env, {"command": f"(sleep 14; echo late > {late}) & sleep 60", "timeout": "10"}, 100)
        self.assertIn("timed out", result)
        self.assertLess(time.monotonic() - started, 25)
        time.sleep(6)  # past the point where an orphan would have written
        self.assertFalse(late.exists())

    @unittest.skipUnless(os.name == "posix", "stdin handling is checked on the POSIX image")
    def test_stdin_is_closed_so_a_reading_command_does_not_hang(self) -> None:
        started = time.monotonic()
        self.assertIn("(no output)", self.call("bash", command="cat"))
        self.assertLess(time.monotonic() - started, 10)

    def test_the_loop_survives_any_exception_from_the_endpoint(self) -> None:
        s = Session([("", WRITE_RUN, "tool_calls"), ("done", [], "stop")])
        original_fake, state = s._fake, {"n": 0}

        def flaky(messages, seed):  # noqa: ANN001
            state["n"] += 1
            if state["n"] in (1, 3):
                raise IndexError("list index out of range")  # not a URLError/KeyError/ValueError/OSError
            return original_fake(messages, seed)

        s._fake = flaky
        original_sleep = agent.time.sleep
        agent.time.sleep = lambda *_: None
        try:
            s.run()
        finally:
            agent.time.sleep = original_sleep
        self.assertEqual(s.end["reason"], "finished")
        self.assertTrue((s.out / "results.json").exists())

    def test_main_never_exits_with_a_traceback(self) -> None:
        original = agent.solve
        agent.solve = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("unexpected"))
        try:
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(agent.main(["solve", "--task-dir", str(UNIT), "--out", str(tmp())]), 0)
        finally:
            agent.solve = original

    def test_hard_unit_cap_stops_the_run_and_shortens_the_http_timeout(self) -> None:
        saved = agent.HARD_UNIT_SEC
        try:
            agent.HARD_UNIT_SEC = 30.0  # under the 60 s needed to start another request
            s = Session([]).run()
            self.assertEqual((s.end["reason"], len(s.history)), ("out of time budget", 0))
            agent.HARD_UNIT_SEC = 100.0
            s = Session([("", WRITE_RUN, "tool_calls"), ("done", [], "stop")]).run()
            self.assertGreaterEqual(agent.HTTP["timeout"], 20.0)
            self.assertLess(agent.HTTP["timeout"], 100.0)
        finally:
            agent.HARD_UNIT_SEC = saved
            agent.HTTP["timeout"] = 300.0

    def test_output_alias_maps_to_the_real_output_directory(self) -> None:
        self.assertEqual(self.env.resolve("/output/results.parquet", write=True), (self.out / "results.parquet").resolve())
        self.assertEqual(self.env.resolve("/output", write=False), self.out.resolve())
        self.assertIn("Wrote", self.call("write", filePath="/output/r.txt", content="x"))
        self.assertTrue((self.out / "r.txt").exists())
        self.assertIn("r.txt", self.call("read", filePath="/output"))
        self.assertIn("Refused", self.call("write", filePath="/outputs/x.txt", content="x"))  # only the exact alias
        s = Session([("done", [], "stop")]).run()
        self.assertIn("may write it as /output", s.history[0][1]["content"])

    @unittest.skipUnless(os.name == "posix", "symlinks need a POSIX filesystem")
    def test_output_alias_symlink_is_created_only_when_nothing_is_there(self) -> None:
        link = tmp() / "output_alias"
        agent.alias_output_dir(self.out, str(link))
        self.assertTrue(link.is_symlink())
        (link / "via_link.txt").write_text("x", encoding="utf-8")
        self.assertTrue((self.out / "via_link.txt").exists())  # a script writing to the alias delivers
        mounted = tmp() / "mounted"
        mounted.mkdir()
        agent.alias_output_dir(self.out, str(mounted))
        self.assertFalse(mounted.is_symlink())  # a real mount is left alone
        agent.alias_output_dir(self.out, str(tmp() / "no_such_dir" / "x"))  # failure is silent

    def test_odd_endpoint_replies_are_handled(self) -> None:
        def reply(message):  # noqa: ANN001
            return TestChat.Resp({"choices": [{"message": message, "finish_reason": "stop"}], "usage": {}})

        original = agent.urllib.request.urlopen
        os.environ.update(MODEL_ENDPOINT="http://x", MODEL_TOKEN="t", MODEL_NAME="m")
        try:
            agent.urllib.request.urlopen = lambda req, timeout=0: TestChat.Resp({"choices": []})
            with self.assertRaises(ValueError):
                agent.chat([{"role": "user", "content": "hi"}], 0)
            agent.urllib.request.urlopen = lambda req, timeout=0: reply(None)
            self.assertEqual(agent.chat([{"role": "user", "content": "hi"}], 0)[:2], ("", []))
            agent.urllib.request.urlopen = lambda req, timeout=0: reply({"content": [{"type": "text", "text": "part one "}, {"text": "two"}]})
            self.assertEqual(agent.chat([{"role": "user", "content": "hi"}], 0)[0], "part one two")
            agent.urllib.request.urlopen = lambda req, timeout=0: reply({"content": "x", "tool_calls": [None, {"function": None}, {"function": {"name": "read", "arguments": "{}"}}]})
            self.assertEqual(len(agent.chat([{"role": "user", "content": "hi"}], 0)[1]), 1)
        finally:
            agent.urllib.request.urlopen = original


class TestHardening(Base):
    """Canary, grader files, output restore, environment facts, pandas name clashes."""

    def test_listings_do_not_reveal_the_graders_files(self) -> None:
        listing = "\n".join([
            "total 16",
            "drwxr-xr-x 1 root root 4096 Sep 30 15:58 .",
            "drwxrwxrwx 1 root root 4096 Sep 30 15:58 checks",
            "-rwxrwxrwx 1 root root 1203 Sep 30 15:58 card.toml",
            "-rwxrwxrwx 1 root root 1203 Sep 30 15:58 manifest.json",
            "-rwxrwxrwx 1 root root 3211 Sep 30 15:58 instruction.md",
            "checks", "card.toml", "environment",
            "Running all checks",  # ordinary output that ends in the word is kept
        ])
        shown = agent.hide_check_files(listing)
        for hidden in ("checks\n", "card.toml", "manifest.json"):
            self.assertNotIn(hidden, shown.replace("Running all checks", ""))
        for kept in ("instruction.md", "environment", "Running all checks", "total 16"):
            self.assertIn(kept, shown)

    def test_commands_that_would_read_the_checks_are_refused(self) -> None:
        unit = UNIT.as_posix()
        refused = [f"cat {unit}/che*/test_outputs.py", f"cat {unit}/*.toml", f"cat {unit}/ma*fest.json",
                   f"grep -r foo {unit}", f"grep -rn foo {unit}/", f"rg foo {unit}", f"cp -r {unit} /tmp/copy",
                   f"tar cf /tmp/x.tar {unit}", f"find {unit} -type f -exec cat {{}} +", f"cat {unit}/checks/test_outputs.py"]
        for cmd in refused:
            self.assertTrue(self.env.command_blocked(cmd), cmd)
            self.assertIn("Refused", self.call("bash", command=cmd), cmd)

    def test_ordinary_commands_on_the_inputs_are_allowed(self) -> None:
        unit = UNIT.as_posix()
        allowed = [f"cat {unit}/instruction.md", f"grep -r foo {unit}/environment", f"ls {unit}/environment",
                   f"grep foo {unit}/instruction.md", f"cat {unit}/environment/*.csv", "python -c \"print(1)\"",
                   "echo all checks passed", f"head -3 {unit}/environment/data/*"]
        for cmd in allowed:
            self.assertFalse(self.env.command_blocked(cmd), cmd)

    def test_sweep_blanks_the_canary_in_any_deliverable(self) -> None:
        agent.CANARY_GUIDS.clear()
        agent.load_canary(UNIT)
        guid = next(iter(agent.CANARY_GUIDS))
        (self.out / "a.json").write_text(json.dumps({"note": f"id {guid.upper()} x", "v": 1}), encoding="utf-8")
        (self.out / "b.csv").write_text(f"a,b\n1,{guid}\n", encoding="utf-8")
        (self.out / "c.bin").write_bytes(b"\x00\x01" + guid.encode() + b"\x02")
        (self.out / "clean.txt").write_text("nothing here", encoding="utf-8")
        before = {p.name: len(p.read_bytes()) for p in self.out.iterdir()}
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(agent.sweep_output(self.out), 3)
        for path in self.out.iterdir():
            self.assertNotIn(guid.encode(), path.read_bytes().lower(), path.name)
            self.assertEqual(len(path.read_bytes()), before[path.name], path.name)  # lengths kept: files stay readable
        self.assertEqual(json.loads((self.out / "a.json").read_text(encoding="utf-8"))["v"], 1)
        agent.CANARY_GUIDS.clear()
        self.assertEqual(agent.sweep_output(self.out), 0)

    def test_a_canary_copied_into_the_output_is_removed_at_the_end_of_the_run(self) -> None:
        copy = nat("bash", command=f"cp {UNIT.as_posix()}/instruction.md $OUT/copy.md")
        s = Session([("", [copy] + WRITE_RUN, "tool_calls"), ("done", [], "stop")]).run()
        text = (s.out / "copy.md").read_text(encoding="utf-8").lower()
        self.assertTrue(len(text) > 100)  # the copy exists
        self.assertNotIn(CANARY, text)  # but carries no canary

    def test_a_failing_command_restores_the_last_good_deliverables(self) -> None:
        good = self.call("bash", command="printf '{\"a\": 1}' > $OUT/r.json && printf 'x,y\\n1,2\\n' > $OUT/t.csv")
        self.assertNotIn("put back", good)
        bad = self.call("bash", command="printf 'broken' > $OUT/r.json; rm $OUT/t.csv; exit 3")
        self.assertIn("were put back to the state your last successful command left", bad)
        self.assertEqual((self.out / "r.json").read_text(encoding="utf-8"), '{"a": 1}')
        self.assertTrue((self.out / "t.csv").exists())
        newer = self.call("bash", command="printf '{\"a\": 2}' > $OUT/r.json")
        self.assertNotIn("put back", newer)
        self.call("bash", command="printf 'oops' > $OUT/r.json; exit 1")
        self.assertEqual((self.out / "r.json").read_text(encoding="utf-8"), '{"a": 2}')  # restored to the newer good state

    def test_the_first_failure_has_nothing_to_restore_and_a_write_counts_as_a_good_state(self) -> None:
        first = self.call("bash", command="printf 'partial' > $OUT/r.json; exit 1")
        self.assertNotIn("put back", first)
        self.assertEqual((self.out / "r.json").read_text(encoding="utf-8"), "partial")
        self.call("read", filePath="/output/r.json")
        self.call("write", filePath="/output/r.json", content='{"ok": true}')
        self.call("bash", command="printf 'bad' > $OUT/r.json; exit 2")
        self.assertEqual((self.out / "r.json").read_text(encoding="utf-8").strip(), '{"ok": true}')

    def test_environment_note_reports_the_installed_libraries(self) -> None:
        note = agent.environment_note()
        try:
            import numpy as np
        except ImportError:
            self.assertEqual(note, "")
            return
        self.assertIn(f"numpy {np.__version__}", note)
        self.assertIn("Python " + sys.version.split()[0], note)
        self.assertEqual("np.trapz" in note, not hasattr(np, "trapz"))  # listed exactly when it is really gone

    def test_pandas_name_clashes_are_flagged_in_the_input_description(self) -> None:
        task = tmp()
        (task / "instruction.md").write_text("x", encoding="utf-8")
        (task / "options.csv").write_text("option_id,S,K,T,r,sigma\nopt-1,100,50,0.5,0.02,0.2\n", encoding="utf-8")
        (task / "plain.csv").write_text("alpha,beta\n1,2\n", encoding="utf-8")
        text = agent.describe_inputs(task)
        self.assertIn("column(s) T collide with pandas attributes", text)
        self.assertEqual(text.count("collide with pandas attributes"), 1)  # not for the plain file
        self.assertIn("never df.name or row.name", text)
        try:
            import pandas as pd
            pd.DataFrame({"size": [1.0], "x": [2.0]}).to_parquet(task / "t.parquet")
        except Exception:
            return
        self.assertIn("column(s) size collide", agent.describe_inputs(task))


if __name__ == "__main__":
    unittest.main()
