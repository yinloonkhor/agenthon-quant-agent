"""Track 1 agent, version 3_8 ("hybrid"): version 3_7 (native tool calling, below) plus, from version 3_6, the
harness's output checks (a note in the closing reminder when the output folder changed, and one hold of a final_answer
whose outputs would fail before any number is checked), continuation of cut write_file/append_file calls (the complete
lines of the cut content are saved and the model is asked to append the rest), and a `python` notebook tool: a
persistent restricted session (smolagents' LocalPythonExecutor, set up as 3_6's CodeAgent sets it up) for looking at
the inputs and small calculations; the solution still goes in script files run in real Python.

Version 3_7's description follows.

Track 1 agent, version 05 (experimental): version 04 with NATIVE TOOL CALLING instead of code in the text.

Contract: `solve --task-dir /input --out /app/output`. The only model is the House route
($MODEL_ENDPOINT/v1/chat/completions, $MODEL_NAME, bearer $MODEL_TOKEN).

Loop: every request sends an OpenAI `tools` list; the model acts only through tool calls (write_file, append_file,
edit_file, run_file, read_file, load_skill, load_helpers, final_answer). The history is kept in the native format
(an assistant message with `tool_calls`, then one `tool` message per call), as in the harnesses Nemotron 3 Super was
trained on (OpenHands, OpenCode, Codex, Qwen Code). smolagents' ToolCallingAgent is not used: it replays earlier
calls as text ("Calling tools: [...]") in assistant messages and their results as user messages, runs several calls
of one reply in parallel threads, and rejects final_answer next to other calls. This loop runs the calls of a reply
in order. Scripts run in real Python with run_file (tools.py); there is no persistent Python session.

Budget: at most 24 model requests (the House allows 25; one spare); a counting wrapper refuses any request beyond
24. The run ends at final_answer, at the cap, at the time cap, or after two replies in a row with no tool call.

Kept from version 04: the task message with full input paths, the canary scrub and the final sweep, the BM25 picks
delivered with the output of call 1 (Library queue), the closing <system-reminder> (steps left, load reminder, cut
note), results cut to about 1,500 characters, the reasoning settings, the seed, no SDK retries.
"""
from __future__ import annotations

import argparse
import inspect
import ast
import json
import os
import pathlib
import re
import sys
import threading
import time

os.environ.setdefault("HOME", "/tmp")  # the platform runs as uid 65534 with no home and a read-only root
os.environ.setdefault("HF_HOME", "/tmp/hf")
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import support  # noqa: E402
import tools as toolbox  # noqa: E402

MAX_REQUESTS = 24
HARD_UNIT_SEC = float(os.environ.get("AGENT_HARD_CAP_SEC", "600"))
PROCESS_START = time.monotonic()  # the platform's clock starts with the process
OBSERVATION_CHARS = 1500  # tool results sent back are cut to this, keeping the tail of a traceback
LOAD_BUDGET_CHARS = 30000  # total level-2 text (skills and helper groups) the model may load in one run
MAX_OUTPUT_TOKENS = 4000  # per request, thinking included (competition limit)
REASONING_BUDGET = 1500  # thinking tokens per reply, sent with every request (AGENT_REASONING_BUDGET overrides)
LOAD_REMINDERS = 3  # the load reminder repeats after each output until something is loaded, at most this often
RUN_TIMEOUT_SEC = 120  # per script run (run_file)
STEP_TIMEOUT_SEC = RUN_TIMEOUT_SEC + 30  # per python (notebook) call, as 3_6's step timeout, so run_file stops first
SILENT_REPLIES = 2  # this many replies in a row without a tool call end the run
MAX_SALVAGES = 2  # a cut write_file/append_file is salvaged at most this often in a row for the same file

SYSTEM_PROMPT = """You are an expert quantitative-finance programmer. You solve the task by writing Python scripts and running them, using the tools you are given.
Act only through tool calls. One reply may hold several tool calls; they run in order.
Scripts run in full Python with the work directory as the current directory; each script reads its inputs and saves
what a later script needs. Files you write persist. If a script fails, you get its traceback with the failing line.
Roles: python(code) is a notebook for looking at the inputs and small calculations; its variables persist between
calls. The solution goes in script files, written in sections (write_file, then append_file), fixed with edit_file and
run with run=true. write_file on an existing script is refused.
Each tool result ends with a <system-reminder> from the harness: the steps left and any note about your last reply.
Follow it in your next reply.

How to spend your calls:
- Call 1: inspect the inputs in the notebook, python(code): print what the previews in the task do not show (shapes,
  columns, dtypes, ranges). In the same reply, load the skills and helper groups whose cards fit the task
  (load_skill, load_helpers).
- Call 2: write the full solution as solve.py, with asserts on the key invariants, saving every deliverable, and run
  it: write_file("solve.py", code, run=true).
- Each reply is cut at 4,000 tokens, thinking included. If solve.py is long, write it in sections:
  write_file("solve.py", part_1) now, append_file("solve.py", part_2, run=true) next.
- Later calls: fix only what failed, with edit_file("solve.py", old_text, new_text, run=true); it shows the edited
  lines and the new output. An existing script is never rewritten: write_file on it is refused. If the same error
  appears twice, change approach.
- Print only key numbers and shapes, never whole tables.
- When the deliverables are saved and your asserts pass, call final_answer("done").
- When 2 or fewer steps are left: save whatever outputs you have and call final_answer("done").

{instructions}"""

INSTRUCTIONS = """Task rules:
- Paths in the task text may be written for another layout (for example /app/data/...): use the real paths given in
  the task message. Save deliverables only in the output directory named there.
- Implement exactly the methods, formulas, conventions, file names, columns, formats and units the task states.
  Compute everything from the inputs; never hardcode results or write placeholder values.
- Read columns with df["name"], never df.name (row.T is the transpose, not the column T).
- No network. Libraries: numpy, pandas, scipy, pyarrow, statsmodels, scikit-learn, arch."""

CUT_NOTE = (f"\nYour last reply was cut at the {MAX_OUTPUT_TOKENS:,}-token output limit and its tool call was lost: "
            "nothing was written or run. Send the same content in parts of at most about 120 lines: write_file with "
            "the first part, then append_file with the next, each with run=true.")
NOT_RUN_NOTE = ("\n(Not run yet. Run each section as you add it, with run=true, so an error shows while it is small; "
                "every section left unrun is checked only at the end.)")
NOTHING_SAVED = ("\nYour script ran, but none of the {n} files named in the task is saved yet. Save each output file in "
                 "the section that computes it, so the work done so far counts.")
LATE_MISSING = ("\nFew requests are left and {k} of {n} files named in the task are still not saved: {names}. Save what "
                "you have now.")
LATE_LEFT = 6  # requests left at which missing named files are pointed out once
WATCHDOG_MARGIN_SEC = 15  # the process ends this long before the hard cap, whatever step is running
WATCHDOG: list = []  # the running watchdog timer; cancelled when the run ends normally
# Super never loaded a skill or helper group in twelve runs of version 02 and guessed helper names instead; notes at
# the end of the output, in a system reminder, were followed more often than notes inside it.
LOAD_REMINDER = ("\nNothing is loaded yet: call load_skill and load_helpers for each card that fits the task. "
                 "load_helpers lists the group's real function names and arguments; do not guess them.")
NO_CALL_NOTE = ("\nYour last reply had no tool call, so nothing ran. Act with a tool call (for example write_file with "
                "run=true), or call final_answer when the deliverables are saved.")
REMINDER_OPEN, REMINDER_CLOSE = "\n\n<system-reminder>", "\n</system-reminder>"
# From version 3_6: plain facts about the saved outputs, reported when the output folder changed.
OUTPUT_PROBLEMS = "\nOutput check by the harness (fix these in your code and save again):\n{items}"
OUTPUT_OK = "\nOutput check by the harness: {n} file(s) saved; all open, nothing named is missing, no NaN or empty values."
FINISH_HELD = ("Not finished: the outputs would fail before any number is checked:\n{items}\nFix them and save again, "
               "then call final_answer(\"done\").")
SALVAGED = ("Your {tool} call was cut at the output limit; its first {n} complete lines were saved to {path}. Continue "
            "with append_file(\"{path}\", ...), starting from the line after: {line}; then run it.")
SESSION_HINT = ("[The notebook reports only the top-level statement, not the line inside a function where it failed. "
                "Put this computation in a script (write_file with run=true) to see the failing line.]")


def session_error_note(error: str, code: str) -> str:
    """For an error in notebook code (from 3_6): the code lines that mention a name or key quoted in the error message
    (at most 3, numbered; none when the message names nothing), then SESSION_HINT. Errors from run_file scripts
    already carry their traceback and get nothing; nor do refusals, whose own message says what to do."""
    if "ScriptFailed" in error or "Code execution failed" not in error:
        return ""
    if "so it was not overwritten" in error or "the edit would break" in error:
        return ""
    reason = error.split(" due to: ", 1)[-1]
    names = {g for pair in re.findall(r"'([^'\n]{1,40})'|`([^`\n]{1,40})`", reason) for g in pair if g.strip()}
    shown = []
    for number, line in enumerate((code or "").splitlines(), 1):
        if any(n in line for n in names) and len(shown) < 3:
            shown.append(f"  line {number}: {line.strip()[:160]}")
    found = ("\n[Lines of your code that mention " + ", ".join(repr(n) for n in sorted(names)) + ":]\n"
             + "\n".join(shown)) if shown else ""
    return found + "\n" + SESSION_HINT


# --- recovering the content of a write_file/append_file call cut at the output limit ---

ESCAPES = {"n": "\n", "t": "\t", '"': '"', "\\": "\\", "/": "/", "r": "\r", "b": "\b", "f": "\f"}


def json_string_prefix(raw: str, i: int) -> tuple[str, bool, int]:
    """Decode a JSON string whose opening quote is just before raw[i], tolerating a cut anywhere (mid-escape too:
    an incomplete escape at the end is dropped). Returns (text, closed, index after it)."""
    out: list[str] = []
    n = len(raw)
    while i < n:
        c = raw[i]
        if c == '"':
            return "".join(out), True, i + 1
        if c != "\\":
            out.append(c)
            i += 1
            continue
        if i + 1 >= n:
            break  # cut right after the backslash
        e = raw[i + 1]
        if e != "u":
            out.append(ESCAPES.get(e, e))
            i += 2
            continue
        digits = raw[i + 2:i + 6]
        if len(digits) < 4:
            break  # cut inside \uXXXX
        try:
            code = int(digits, 16)
        except ValueError:
            break
        i += 6
        if 0xD800 <= code < 0xDC00:  # a high surrogate: its low half follows as another \uXXXX
            low = raw[i:i + 6]
            if len(low) < 6 and raw[i:].startswith("\\u"[:len(low)]):
                break  # cut inside the pair
            if low.startswith("\\u"):
                try:
                    low_code = int(low[2:], 16)
                except ValueError:
                    low_code = 0
                if 0xDC00 <= low_code < 0xE000:
                    out.append(chr(0x10000 + ((code - 0xD800) << 10) + (low_code - 0xDC00)))
                    i += 6
                    continue
            out.append("�")
            continue
        out.append("�" if 0xDC00 <= code < 0xE000 else chr(code))
    return "".join(out), False, n


def partial_json_object(raw: str) -> dict[str, tuple[object, bool]]:
    """The top-level fields of a JSON object that may be cut anywhere: {key: (value, complete)}. String values are
    decoded (a cut one partly); other values are kept as their raw text, parsed if complete."""
    fields: dict[str, tuple[object, bool]] = {}
    raw = raw or ""
    i, n = 0, len(raw)

    def skip(k: int) -> int:
        while k < n and raw[k] in " \t\r\n,":
            k += 1
        return k

    i = skip(i)
    if i >= n or raw[i] != "{":
        return fields
    i += 1
    while True:
        i = skip(i)
        if i >= n or raw[i] != '"':
            return fields
        key, closed, i = json_string_prefix(raw, i + 1)
        if not closed:
            return fields
        while i < n and raw[i] in " \t\r\n":
            i += 1
        if i >= n or raw[i] != ":":
            return fields
        i += 1
        while i < n and raw[i] in " \t\r\n":
            i += 1
        if i >= n:
            return fields
        if raw[i] == '"':
            value, closed, i = json_string_prefix(raw, i + 1)
            fields[key] = (value, closed)
            if not closed:
                return fields
            continue
        m = re.match(r"[^,}]*", raw[i:])
        text = m.group(0).strip()
        i += m.end()
        complete = i < n
        try:
            fields[key] = (json.loads(text), complete)
        except ValueError:
            fields[key] = (text, False)
        if not complete:
            return fields


def recover_cut_write(raw: str) -> tuple[str, str] | None:
    """(path, kept content) of a cut write_file/append_file call: the path must be complete; of the content, a cut
    one keeps its complete lines (up to its last newline), a complete one is kept whole. None if nothing is kept."""
    fields = partial_json_object(raw)
    path, path_ok = fields.get("path", (None, False))
    content, closed = fields.get("content", (None, False))
    if not (isinstance(path, str) and path_ok and path.strip() and isinstance(content, str)):
        return None
    kept = content if closed else content[:content.rfind("\n") + 1]
    return (path, kept) if kept.strip() else None


class Notebook:
    """The python tool: a persistent restricted session, smolagents' LocalPythonExecutor configured as version 3_6's
    CodeAgent configures it (any import, the guarded open, run_file, edit_file, load_skill, load_helpers; print output
    captured). The executor's own timeout only reports after the code has finished (its thread pool waits on exit),
    so each call runs in a daemon thread that is waited on for STEP_TIMEOUT_SEC; a call still running then is
    reported, and the session refuses new code until it ends."""

    def __init__(self, functions: dict) -> None:
        self.functions = functions
        self.executor = None
        self.busy: threading.Thread | None = None

    def start(self):
        if self.executor is None:
            from smolagents.local_python_executor import LocalPythonExecutor

            self.executor = LocalPythonExecutor(["*"], max_print_outputs_length=OBSERVATION_CHARS,
                                                additional_functions=self.functions, timeout_seconds=None)
            self.executor.send_tools({})
        return self.executor

    def __call__(self, code: str) -> tuple[bool, str]:
        """(ok, text): what the code printed and, if it ends with an expression, its value; or the error."""
        if self.busy is not None and self.busy.is_alive():
            return False, ("ERROR: the previous python call is still running, so this code did not run. Use the "
                           "file tools meanwhile, and make notebook code faster.")
        try:
            executor = self.start()
        except Exception as exc:
            return False, f"ERROR: the python notebook is not available ({type(exc).__name__}: {exc})"
        box: dict = {}

        def work() -> None:
            try:
                box["result"] = executor(code)
            except BaseException as exc:  # noqa: BLE001 - reported to the model
                box["error"] = exc

        thread = threading.Thread(target=work, daemon=True)
        thread.start()
        thread.join(STEP_TIMEOUT_SEC)
        if thread.is_alive():
            self.busy = thread
            return False, (f"ERROR: the python call was still running after {STEP_TIMEOUT_SEC} seconds; it goes on in "
                           "the background. Put slow work in a script run with run=true (stopped after "
                           f"{RUN_TIMEOUT_SEC} seconds).")
        logs = str(executor.state.get("_print_outputs", "") or "")
        if "error" in box:
            error = str(box["error"])
            text = (f"Execution logs:\n{logs.rstrip()}\n" if logs.strip() else "") + f"ERROR: {error}"
            return False, text + session_error_note(error, code)
        result = box["result"]
        text = logs.rstrip()
        try:
            body = ast.parse(code).body
        except SyntaxError:
            body = []
        if result.output is not None and body and isinstance(body[-1], ast.Expr):
            shown = str(result.output)
            if len(shown) > toolbox.RESULT_LIMIT:
                shown = shown[:toolbox.RESULT_LIMIT] + "...[cut]"
            text += ("\n" if text else "") + f"Out: {shown}"
        return True, text or "(no output)"


def cap_text(text: str, limit: int = OBSERVATION_CHARS) -> str:
    """Keep the head and, mostly, the tail (where a traceback ends) of a long observation."""
    if len(text) <= limit:
        return text
    head = limit // 5
    return text[:head] + f"\n...[{len(text) - limit} characters cut]...\n" + text[-(limit - head):]


log = support.log
AGENT_DIR = pathlib.Path(__file__).resolve().parent  # holds the helpers package; on the scripts' import path too


def run_seed() -> int | None:
    """The harness's QFBENCH_SEED as an integer, sent with every request (rule 4: pin the seed where the API
    supports it); None when it is unset or not a number."""
    try:
        return int(os.environ["QFBENCH_SEED"])
    except (KeyError, ValueError):
        return None


def reasoning_settings() -> dict:
    """The reasoning switches sent with every request: low effort, and a cap on the thinking tokens (the route
    enforces it; without it 36 of 154 replies in twelve runs of version 02 hit the 4,000-token limit).
    AGENT_LOW_EFFORT=0 turns low effort off; AGENT_REASONING_BUDGET overrides the cap, 0 sends none."""
    kwargs: dict = {}
    if os.environ.get("AGENT_LOW_EFFORT", "1") != "0":
        kwargs["low_effort"] = True
    body: dict = {}
    try:
        budget = int(os.environ.get("AGENT_REASONING_BUDGET", str(REASONING_BUDGET)))
    except ValueError:
        budget = 0
    if budget > 0:
        kwargs["reasoning_budget"] = budget
        body["reasoning_budget"] = budget
    if kwargs:
        body["chat_template_kwargs"] = kwargs
    return body


def helpers_enabled() -> bool:
    """AGENT_HELPERS=none removes the helper cards and load_helpers (for with-and-without comparisons)."""
    return os.environ.get("AGENT_HELPERS", "all").strip().lower() != "none"


class Library:
    """Two-level skills and helpers. The prompt shows level 1 (one card each); the model calls load_skill(name) or
    load_helpers(group) to get level 2. The loaded text is queued and added to that step's tool results after the
    usual cut, so it reaches the next request in full; the total is capped at LOAD_BUDGET_CHARS."""

    def __init__(self) -> None:
        _, _, self.cards, self.bodies = support.load_skills()
        self.helpers = None
        if helpers_enabled():
            try:
                import helpers

                self.helpers = helpers
            except Exception as exc:  # a broken helper package must not stop the run
                log(f"helpers unavailable: {type(exc).__name__}: {exc}")
        self.queue: list[str] = []
        self.loaded: list[str] = []
        self.used = 0

    def _add(self, key: str, title: str, text: str) -> str:
        if key in self.loaded:
            return f"{title} is already loaded (see its text in an earlier step)"
        if self.used + len(text) > LOAD_BUDGET_CHARS:
            raise ValueError(f"load budget used ({self.used} of {LOAD_BUDGET_CHARS} characters): load only what the "
                             "task needs")
        self.used += len(text)
        self.loaded.append(key)
        self.queue.append(f"=== {title} ===\n{text}")
        log(f"model loaded {key}")
        return f"{title} loaded ({len(text)} characters); its full text follows this step's results"

    def load_skill(self, name: str) -> str:
        """Load a skill's full text by its card name."""
        if name not in self.bodies:
            raise ValueError(f"no skill {name!r}; skills: {', '.join(sorted(self.bodies))}")
        return self._add(f"skill:{name}", f"SKILL {name}", self.bodies[name])

    def load_helpers(self, group: str) -> str:
        """Load a helper group's function list and usage line by its card name."""
        if self.helpers is None:
            raise ValueError("helpers are not available in this run")
        if group not in self.helpers.GROUPS:
            raise ValueError(f"no helper group {group!r}; groups: {', '.join(self.helpers.GROUPS)}")
        return self._add(f"helpers:{group}", f"HELPERS {group}", self.helpers.index(group))

    def take(self) -> str:
        """The queued level-2 text, emptied."""
        text = "\n\n".join(self.queue)
        self.queue.clear()
        return text

    def cards_block(self) -> str:
        """Level 1 for the prompt: the skill cards and the helper-group cards."""
        parts = []
        if self.bodies:
            parts.append("SKILL CARDS (method guidance; load_skill gives the full text):\n"
                         + "\n".join(f"- {name}: {desc}" for name, desc in self.cards))
        if self.helpers is not None:
            parts.append("HELPER GROUP CARDS (tested functions; load_helpers lists a group's functions with a "
                         "usage line):\n" + self.helpers.cards())
        if not parts:
            return ""
        how = ("\n\nSKILLS AND HELPERS: below are one-line cards. In call 1, in the same reply as your input "
               "inspection, load the ones this task needs (usually one skill and one or two helper groups); the full "
               "text arrives with that step's results. Load nothing that does not fit.")
        if self.helpers is not None:
            how += (" Import helpers in your scripts with `from helpers.<group> import <function>`. Every convention "
                    "is an argument: pass the one the task states. When the task gives its own formula, the formula "
                    "wins over a helper. If the task allows only certain libraries (for example the standard "
                    "library), do not use helpers.")
        return how + "\n" + "\n\n".join(parts)


def preload(library: Library, instruction: str) -> None:
    """Choose the skill and helper groups that fit the task and queue their text for after call 1, as if the model
    had loaded them itself. With the same texts in the first message, Super wrote the whole solution at once and most
    replies hit the token limit; when it loaded them itself after its first look at the inputs, it kept working in
    small steps. AGENT_PRELOAD="skill:x,helpers:y" names them (experiments); otherwise BM25 picks them (retrieve.py),
    unless AGENT_RETRIEVE=0. A skill that does not clearly win is not loaded: the two best are named instead."""
    chosen = [p.strip() for p in os.environ.get("AGENT_PRELOAD", "").split(",") if p.strip()]
    candidates: list[str] = []
    if not chosen and os.environ.get("AGENT_RETRIEVE", "1") != "0":
        import retrieve

        cards = dict(library.cards)
        skills = {name: f"{cards.get(name, '')}\n{body}" for name, body in library.bodies.items()}
        groups = {}
        if library.helpers is not None:
            card_line = {line.split(":", 1)[0].strip("- ").strip(): line
                         for line in library.helpers.cards().splitlines() if ":" in line}
            groups = {g: card_line.get(g, "") + "\n" + library.helpers.index(g) for g in library.helpers.GROUPS}
        load_skills, load_groups, candidates = retrieve.pick(instruction, skills, groups)
        chosen = [f"skill:{s}" for s in load_skills] + [f"helpers:{g}" for g in load_groups]
    for item in chosen:
        kind, _, name = item.partition(":")
        try:
            library.load_skill(name) if kind == "skill" else library.load_helpers(name)
        except Exception as exc:
            log(f"preload {item} failed: {exc}")
    log(f"picked for after call 1: {', '.join(library.loaded) or 'nothing'}"
        + (f"; candidate skills: {', '.join(candidates)}" if candidates else ""))
    if library.queue:
        library.queue.insert(0, "Picked for this task by matching its text and loaded for you (do not load them "
                                "again; load another skill or helper group only if the task needs it).")
    if candidates:
        library.queue.append(f"SKILLS THAT MAY FIT: {' or '.join(candidates)}. Load the one that fits with "
                             "load_skill.")


# --- the tools the model sees (OpenAI function schemas) ---

def _fn(name: str, description: str, properties: dict, required: list[str]) -> dict:
    return {"type": "function", "function": {"name": name, "description": description, "parameters": {
        "type": "object", "properties": properties, "required": required}}}


PATH = {"type": "string", "description": "File path; a relative path is taken from the work directory."}
RUN = {"type": "boolean", "description": "If true and the file is a .py script, run it afterwards (as run_file) and "
                                         "return its output in the same result.", "default": False}
TOOL_SPECS = {
    "write_file": _fn(
        "write_file",
        "Create a new file with the given content. With run=true and a .py file, the script is then run in full "
        "Python and its output (or its traceback) is returned, so writing and running cost one call. At most 6,000 "
        "characters (about 150 lines) per call: write a longer script in parts with append_file. An existing "
        "non-empty .py file is never overwritten: change it with edit_file, or add to it with append_file. Scripts "
        "go in the work folder, not the output folder. Save each output file in the section that computes it, so "
        "partial work counts.",
        {"path": PATH, "content": {"type": "string", "description": "The text of the file (at most 6,000 characters)."},
         "run": RUN},
        ["path", "content"]),
    "append_file": _fn(
        "append_file",
        "Append content to the end of a file (created if missing). Use it to write a long script in sections over "
        "several replies, at most 6,000 characters (about 150 lines) per call. With run=true and a .py file, the "
        "whole script is then run and its output returned: run each section as you add it. Save each output file in "
        "the section that computes it, so partial work counts.",
        {"path": PATH, "content": {"type": "string",
                                   "description": "The text to add at the end of the file (at most 6,000 characters)."},
         "run": RUN},
        ["path", "content"]),
    "edit_file": _fn(
        "edit_file",
        "Replace old_text with new_text in an existing file. old_text must match the file exactly, indentation "
        "included, and occur once (unless replace_all=true); differences in trailing spaces, quotes and dashes are "
        "forgiven. A .py file is changed only if it still parses. Returns the edited lines, numbered. With run=true "
        "and a .py file, the script is then run and its output appended.",
        {"path": PATH,
         "old_text": {"type": "string", "description": "The exact text to replace, copied from the file."},
         "new_text": {"type": "string", "description": "The text to put in its place."},
         "replace_all": {"type": "boolean", "description": "Replace every occurrence of old_text.", "default": False},
         "run": RUN},
        ["path", "old_text", "new_text"]),
    "run_file": _fn(
        "run_file",
        f"Run a Python script in full Python (the work directory is the current directory; the helpers package is "
        f"importable) and return what it printed, or its traceback with the failing line if it fails. A script is "
        f"stopped after {RUN_TIMEOUT_SEC} seconds.",
        {"path": PATH}, ["path"]),
    "python": _fn(
        "python",
        "A notebook: run Python code in a persistent session (imports and variables stay defined between calls) and "
        "return what it printed, and the value of a final expression. Use it to look at the inputs and for small "
        "calculations; the solution goes in script files (write_file, append_file, run=true). It is a restricted "
        "interpreter: on failure it names only the failing top-level statement. run_file, edit_file, load_skill and "
        "load_helpers can be called in it too.",
        {"code": {"type": "string", "description": "The Python code to run."}}, ["code"]),
    "read_file": _fn(
        "read_file",
        "Return numbered lines of a text file: lines offset+1 to offset+limit (at most 400). Use it to look at part "
        "of a script before editing it.",
        {"path": PATH,
         "offset": {"type": "integer", "description": "Lines to skip from the start.", "default": 0},
         "limit": {"type": "integer", "description": "How many lines to return.", "default": 200}},
        ["path"]),
    "load_skill": _fn(
        "load_skill",
        "Load the full text of a skill (method guidance) by its card name. The text arrives with this step's results.",
        {"name": {"type": "string", "description": "The skill's name as on its card."}}, ["name"]),
    "load_helpers": _fn(
        "load_helpers",
        "Load a helper group's function list and usage line by its card name, so that your scripts can import its "
        "functions (from helpers.<group> import <function>). The text arrives with this step's results.",
        {"group": {"type": "string", "description": "The helper group's name as on its card."}}, ["group"]),
    "final_answer": _fn(
        "final_answer",
        "Finish the task. Call it when the deliverables are saved in the output directory and your checks pass.",
        {"answer": {"type": "string", "description": "A short closing note, for example \"done\"."}}, ["answer"]),
}
REFUSALS = (PermissionError, FileExistsError, toolbox.Refused, SyntaxError)  # the file was left as it was


# Tolerant arguments (Aider: apply imperfect calls leniently), but never by guessing a meaning (SWE-agent: a misapplied
# edit hurts more than a clear error). Names whose meaning is unambiguous are mapped; unknown fields that change
# nothing are dropped and named in the result; fields that would change what the call does are refused. In one
# FX carry run, five write_file calls in a row failed on their arguments and the model never saw why.
# each alias lists the fields it can stand for, in order; the first one the tool has is used (write_file has no code
# field, so its code is the file content: Super sent write_file(path, code) twice in a row in one FX carry run)
ALIASES = {"contents": ("content",), "text": ("content",), "code": ("content",), "source": ("code", "content"),
           "file_path": ("path",), "filepath": ("path",), "filename": ("path",), "file": ("path",),
           "old_str": ("old_text",), "new_str": ("new_text",)}
MEANING_FIELDS = {"mode", "append", "overwrite", "insert_line", "line", "start_line", "end_line"}


def normalize_arguments(name: str, args: dict) -> tuple[dict, list[str], str]:
    """(arguments, ignored field names, refusal text or "") for one tool call."""
    params = set(TOOL_SPECS[name]["function"]["parameters"]["properties"]) if name in TOOL_SPECS else set()
    if not params:
        return args, [], ""
    def field(key: str) -> str:
        if key in params:
            return key
        return next((f for f in ALIASES.get(key, ()) if f in params), key)

    out: dict = {}
    for key in sorted(args, key=lambda k: k not in params):  # the tool's own field names win over aliases
        target = field(key)
        if target in params and target not in out:
            out[target] = args[key]
    extra = [key for key in args if field(key) not in params]
    changing = [key for key in extra if key in MEANING_FIELDS]
    if changing:
        return args, [], (f"{name} has no field {', '.join(changing)}; its fields are {', '.join(sorted(params))}. "
                          "To add to a file use append_file; to change part of one use edit_file.")
    return out, extra, ""


def as_bool(value) -> bool:
    return value.strip().lower() in {"true", "1", "yes"} if isinstance(value, str) else bool(value)


class Toolset:
    """Runs one tool call: returns the result text for the model and logs '[smol] tool <name> <path> <outcome>'."""

    def __init__(self, task_dir: pathlib.Path, workdir: pathlib.Path, library: Library,
                 out: pathlib.Path | None = None) -> None:
        self.fns = toolbox.make_tools(task_dir, workdir, RUN_TIMEOUT_SEC, (str(AGENT_DIR),), out)
        self.library = library
        self.ran_ok = False  # a script has run to the end at least once (run=true or run_file)
        session = {"open": self.fns["open"], "run_file": self.fns["run_file"], "edit_file": self.fns["edit_file"]}
        if library.bodies:
            session["load_skill"] = library.load_skill
        if library.helpers is not None:
            session["load_helpers"] = library.load_helpers
        self.notebook = Notebook(session)
        self.impl = {"write_file": self.fns["write_file"], "append_file": self.fns["append_file"],
                     "edit_file": self.fns["edit_file"], "run_file": self.fns["run_file"],
                     "python": self.notebook, "read_file": self.fns["read_file"], "load_skill": library.load_skill,
                     "load_helpers": library.load_helpers, "final_answer": lambda answer="done": "Finished."}
        self.names = [n for n in TOOL_SPECS if not (n == "load_skill" and not library.bodies)
                      and not (n == "load_helpers" and library.helpers is None)]

    def specs(self) -> list[dict]:
        return [TOOL_SPECS[n] for n in self.names]

    def python(self, args: dict) -> str:
        code = args.get("code")
        if not isinstance(code, str) or set(args) - {"code"}:
            log("tool python - error (bad arguments)")
            return f"ERROR: python(code): pass the code as one string argument named code; got {sorted(args)}"
        size = f"{len(code.splitlines())} lines, {len(code)} characters"
        ok, text = self.notebook(code)
        if ok:
            log(f"tool python - {size} ok")
        else:
            reason = text.split("ERROR: ", 1)[-1]
            log(f"tool python - {size} error: {reason[:160]!r}")
        return text

    def call(self, name: str, raw_arguments) -> str:
        if name not in self.names:
            log(f"tool {name} - error (unknown tool)")
            return f"ERROR: there is no tool {name!r}; tools: {', '.join(self.names)}."
        try:
            args = raw_arguments if isinstance(raw_arguments, dict) else json.loads(raw_arguments or "{}")
            if not isinstance(args, dict):
                raise ValueError("not a JSON object")
        except ValueError as exc:
            log(f"tool {name} - error (arguments not JSON)")
            return (f"ERROR: the arguments of {name} were not a complete JSON object ({exc}); nothing was done. "
                    "If your reply was long, it was probably cut at the token limit: write less per call.")
        args, ignored, problem = normalize_arguments(name, args)
        if problem:  # a field that would change the call's meaning: refused, never guessed
            log(f"tool {name} - error (bad arguments: {problem})")
            return f"ERROR: {problem} Nothing was done."
        note = f"\n(ignored argument(s): {', '.join(ignored)})" if ignored else ""
        if ignored:
            log(f"tool {name} - ignored argument(s) {ignored}")
        if name == "python":
            return self.python(args) + note
        return self.call_checked(name, args) + note

    def call_checked(self, name: str, args: dict) -> str:
        run = as_bool(args.pop("run", False)) if name in {"write_file", "append_file", "edit_file"} else False
        if "replace_all" in args:
            args["replace_all"] = as_bool(args["replace_all"])
        fn = self.impl[name]
        target = str(args.get("path") or args.get("name") or args.get("group") or "-")
        try:
            inspect.signature(fn).bind(**args)
        except TypeError as exc:
            params = ", ".join(TOOL_SPECS[name]["function"]["parameters"]["properties"])
            got = ", ".join(sorted(args)) or "none"
            log(f"tool {name} {target} error (bad arguments: got {got}; {exc})")
            return (f"ERROR: {name} takes ({params}), run included where listed; it received ({got}): {exc}. "
                    "Nothing was done.")
        try:
            result = str(fn(**args))
            self.ran_ok = self.ran_ok or name == "run_file"
        except REFUSALS as exc:
            log(f"tool {name} {target} refused: {str(exc)[:160]!r}")
            return f"REFUSED: {exc}"
        except Exception as exc:
            log(f"tool {name} {target} error ({type(exc).__name__}): {str(exc)[:160]!r}")
            return f"ERROR: {type(exc).__name__}: {exc}" if not isinstance(exc, toolbox.ScriptFailed) else f"ERROR: {exc}"
        if not run:
            log(f"tool {name} {target} ok")
            if name in ("write_file", "append_file") and target.endswith(".py"):
                # FX carry appended nine sections without running any, then ran out of time at the first run
                return result + NOT_RUN_NOTE
            return result
        if not target.endswith(".py"):
            log(f"tool {name} {target} ok; run skipped (not .py)")
            return result + "\n(run=true ignored: only .py scripts are run)"
        try:
            output = self.fns["run_file"](target)
        except REFUSALS as exc:
            log(f"tool {name} {target} ok; run refused")
            return f"{result}\nThe run was refused: {exc}"
        except Exception as exc:
            log(f"tool {name} {target} ok; run error ({type(exc).__name__})")
            return f"{result}\n--- run of {pathlib.Path(target).name} failed ---\nERROR: {exc}"
        self.ran_ok = True
        log(f"tool {name} {target} ok; run ok")
        return f"{result}\n--- output of {pathlib.Path(target).name} ---\n{output}"


def start_watchdog(task_dir: pathlib.Path, out: pathlib.Path, seconds: float) -> threading.Timer:
    """End the process shortly before the hard cap, whatever is running (a run of version 3_8 reached 643 s against a
    600 s cap: the time check only ran between steps). The outputs saved so far stay; the canary sweep runs first."""
    def fire() -> None:
        log(f"watchdog: {seconds:.0f}s reached; ending the run with the outputs saved so far")
        try:
            support.load_canary(task_dir)
            support.sweep_output(out)
        except Exception:
            pass
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)

    timer = threading.Timer(max(1.0, seconds), fire)
    timer.daemon = True
    timer.start()
    return timer


def run(task_dir: pathlib.Path, out: pathlib.Path) -> int:
    missing = [k for k in ("MODEL_ENDPOINT", "MODEL_TOKEN", "MODEL_NAME") if not os.environ.get(k)]
    if missing:
        log(f"missing environment: {', '.join(missing)}; no model call made")
        return 0
    WATCHDOG.append(start_watchdog(task_dir, out, HARD_UNIT_SEC - WATCHDOG_MARGIN_SEC
                                   - (time.monotonic() - PROCESS_START)))
    import openai

    calls = {"n": 0, "seed": run_seed()}
    client = openai.OpenAI(base_url=os.environ["MODEL_ENDPOINT"].rstrip("/") + "/v1", api_key=os.environ["MODEL_TOKEN"],
                           max_retries=0, timeout=300)  # an SDK retry would cost a request slot
    settings = {"model": os.environ["MODEL_NAME"], "max_tokens": MAX_OUTPUT_TOKENS,
                "temperature": float(os.environ.get("AGENT_TEMPERATURE", "1.0")), "top_p": 0.95,
                "extra_body": reasoning_settings()}

    def request(messages: list[dict], tool_specs: list[dict]):
        """Every model request goes through here: the cap, the seed, and no tool_choice (the route's default)."""
        if calls["n"] >= MAX_REQUESTS:
            raise RuntimeError("request budget used")
        calls["n"] += 1
        log(f"request {calls['n']}")
        kwargs = dict(settings, messages=messages, tools=tool_specs)
        if calls["seed"] is not None:  # the harness's seed, for reproducible reruns where the route honours it
            try:
                return client.chat.completions.create(seed=calls["seed"], **kwargs)
            except openai.BadRequestError as exc:  # refused before admission: it used no request slot
                log(f"the model route refused the request with a seed ({str(exc)[:120]}); continuing without it")
                calls["seed"] = None
        return client.chat.completions.create(**kwargs)

    workdir = pathlib.Path(os.environ.get("AGENT_WORKDIR", "/tmp/t1_work"))
    workdir.mkdir(parents=True, exist_ok=True)
    os.chdir(workdir)
    support.load_canary(task_dir)
    instruction = support.scrub((task_dir / "instruction.md").read_text(encoding="utf-8"))
    notes, used, _, _ = support.load_skills()
    library = Library()
    toolset = Toolset(task_dir, workdir, library, out)
    log(f"always-on skills: {', '.join(used) or 'none'}; cards: {len(library.cards)} skills, "
        f"{len(library.helpers.GROUPS) if library.helpers else 0} helper groups; tools: {', '.join(toolset.names)}")
    task = (f"TASK SPECIFICATION:\n{instruction}\n\nINPUT FILES, by the paths to read them from (the task text may "
            f"name other paths, such as /app/data/...; use these), with previews:\n"
            f"{support.describe_inputs(task_dir)}\n\nWork directory: {workdir}\n"
            f"Output directory for deliverables: {out} (the task text may write it as /output: same directory)")
    system = SYSTEM_PROMPT.replace("{instructions}", INSTRUCTIONS + support.environment_note() + library.cards_block()
                                   + (f"\n\nSKILLS THAT ALWAYS APPLY:\n{notes}" if notes else ""))
    messages: list[dict] = [{"role": "system", "content": system}, {"role": "user", "content": task}]
    preload(library, instruction)  # its text goes out with the results of call 1
    input_names = frozenset(p.name for p in support.input_files(task_dir))  # never reported as missing outputs
    start = time.monotonic()
    state: dict = {"load_reminders": 0, "silent": 0, "outputs": None, "held": False, "salvage": None,
                   "told_nothing_saved": False, "told_late": False}
    named_files = support.named_outputs(instruction, input_names)

    def closing(cut: bool, no_call: bool) -> str:
        """What follows this step's results: the loaded text in full, then one system reminder. A cut reply whose
        cut call was salvaged gets no cut note here: its tool result says what happened."""
        loaded = library.take()
        extra = f"\n\nLOADED (full text, not cut):\n{loaded}" if loaded else ""
        note = f"\nSteps left: {MAX_REQUESTS - calls['n']}."
        if (not library.loaded and state["load_reminders"] < LOAD_REMINDERS
                and (library.bodies or library.helpers is not None)):
            state["load_reminders"] += 1
            note = LOAD_REMINDER + note
            log(f"note: nothing loaded yet, reminder {state['load_reminders']} added")
        if no_call and not cut:
            note = NO_CALL_NOTE + note
        if cut:
            note = CUT_NOTE + note
            log("note: reply cut at the token limit")
        saved = support.output_state(out)
        if saved and saved != state["outputs"]:  # the outputs changed in this step: check the plain facts
            state["outputs"] = saved
            problems = support.output_problems(out, instruction, input_names)
            if problems:
                note = OUTPUT_PROBLEMS.format(items="\n".join(f"- {p}" for p in problems)) + note
                log(f"note: output check found {len(problems)} problem(s): {problems[:3]}")
            else:
                note = OUTPUT_OK.format(n=len(saved)) + note
                log(f"note: output check ok ({len(saved)} file(s))")
        # The named-file count, only where it changes a decision (FX carry ran six sections that saved nothing, and
        # the output check, which speaks only after a change, never said so): once after the first script run that
        # left every named file unsaved, and once when few requests remain with files still missing.
        missing = [name for name in named_files if not (out / name).exists()]
        if named_files and toolset.ran_ok and len(missing) == len(named_files) and not state["told_nothing_saved"]:
            state["told_nothing_saved"] = True
            note = NOTHING_SAVED.format(n=len(named_files)) + note
            log("note: a script ran but no named file is saved yet")
        if named_files and missing and MAX_REQUESTS - calls["n"] <= LATE_LEFT and not state["told_late"]:
            state["told_late"] = True
            note = LATE_MISSING.format(k=len(missing), n=len(named_files), names=", ".join(missing)) + note
            log(f"note: {len(missing)} named file(s) still missing with few requests left")
        return extra + REMINDER_OPEN + note + REMINDER_CLOSE

    def finish_held() -> str | None:
        """Hold the first final_answer once if a file the task names is missing, empty or does not open (a run that
        ends there scores zero), while at least 3 requests and some time remain. Values are not judged here.
        Returns the FINISH_HELD text, or None to let the run finish."""
        if (state["held"] or MAX_REQUESTS - calls["n"] < 3
                or time.monotonic() - start > HARD_UNIT_SEC - 120):
            return None
        fatal = [p for p in support.output_problems(out, instruction, input_names)
                 if p.endswith(("is empty", "has a header but no rows")) or "are not saved yet" in p
                 or "does not open" in p]
        if not fatal:
            return None
        state["held"] = True
        log(f"final_answer held back once: {fatal}")
        return FINISH_HELD.format(items="\n".join(f"- {p}" for p in fatal))

    def salvage(name: str, raw: str) -> tuple[str, str] | None:
        """For a write_file/append_file call cut at the output limit: save the complete lines of its content (no
        run). Returns (tool result, arguments for the history), or None when nothing could be saved."""
        found = recover_cut_write(raw)
        if found is None:
            return None
        path, kept = found
        last = state["salvage"]
        if last and last[0] == path and last[1] >= MAX_SALVAGES:
            log(f"note: cut {name} to {path} not salvaged ({MAX_SALVAGES} salvages in a row already)")
            return None
        result = toolset.call(name, {"path": path, "content": kept})
        if result.startswith(("REFUSED", "ERROR")):  # nothing saved: its message, and the cut note
            return result, json.dumps({"path": path, "content": kept})
        lines = kept.splitlines()
        shown = next((line for line in reversed(lines) if line.strip()), "")
        shown = shown if len(shown) <= 200 else shown[:200] + "..."
        state["salvage_now"] = path
        log(f"note: cut {name} salvaged {len(lines)} lines to {path}")
        return (SALVAGED.format(tool=name, n=len(lines), path=path, line=shown),
                json.dumps({"path": path, "content": kept}))

    try:
        while calls["n"] < MAX_REQUESTS:
            if time.monotonic() - start > HARD_UNIT_SEC - 60:
                log("time cap reached: stopping")
                break
            choice = request(messages, toolset.specs()).choices[0]
            reply = choice.message
            cut = choice.finish_reason == "length"
            tool_calls = list(reply.tool_calls or [])
            assistant: dict = {"role": "assistant", "content": reply.content or ""}
            if not tool_calls:
                messages.append(assistant)
                state["silent"] = 0 if cut else state["silent"] + 1
                log(f"reply without a tool call ({len(reply.content or '')} characters of text; "
                    f"finish_reason {choice.finish_reason})")
                if state["silent"] >= SILENT_REPLIES:
                    log(f"{SILENT_REPLIES} replies in a row without a tool call: stopping")
                    break
                state["salvage"] = None
                messages.append({"role": "user", "content": closing(cut, no_call=True).lstrip("\n")})
                continue
            state["silent"] = 0
            state["salvage_now"] = None
            history_calls, results, finished = [], [], False
            for i, tc in enumerate(tool_calls):
                call_id = tc.id or f"call_{calls['n']}_{i}"
                name, raw = tc.function.name, tc.function.arguments
                try:  # the route parses the history's arguments as JSON: a cut call goes back as {}
                    json.loads(raw or "{}")
                    history_raw, complete = raw or "{}", True
                except ValueError:
                    history_raw, complete = "{}", False
                saved = None
                if finished:
                    log(f"tool {name} - skipped (after final_answer)")
                    result = "Not run: final_answer came first."
                elif cut and not complete and name in ("write_file", "append_file") \
                        and (saved := salvage(name, raw)) is not None:
                    result, history_raw = saved  # its complete lines were saved; nothing ran
                elif name == "final_answer" and (held := finish_held()) is not None:
                    log("tool final_answer - held")
                    result = held
                else:
                    result = toolset.call(name, raw)
                    finished = name == "final_answer"
                history_calls.append({"id": call_id, "type": "function",
                                      "function": {"name": name, "arguments": history_raw}})
                results.append((call_id, cap_text(result)))
            assistant["tool_calls"] = history_calls
            messages.append(assistant)
            if finished:
                break
            now = state.pop("salvage_now", None)
            if now is None:
                state["salvage"] = None
            else:
                last = state["salvage"]
                state["salvage"] = (now, last[1] + 1 if last and last[0] == now else 1)
            tail = closing(cut and now is None, no_call=False)
            for k, (call_id, text) in enumerate(results):
                messages.append({"role": "tool", "tool_call_id": call_id,
                                 "content": text + (tail if k == len(results) - 1 else "")})
    finally:
        log(f"requests used: {calls['n']}; elapsed {time.monotonic() - start:.0f}s; "
            f"loaded: {', '.join(library.loaded) or 'nothing'}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Track 1 agent (native tool calling)")
    parser.add_argument("verb", choices=["solve"])
    parser.add_argument("--task-dir", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    task_dir, out = pathlib.Path(args.task_dir), pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    try:
        return run(task_dir, out)
    except Exception as exc:  # whatever was written is still scored; never exit with a traceback
        log(f"stopped: {type(exc).__name__}: {exc}")
        return 0
    finally:
        while WATCHDOG:  # the run ended in time: no exit is needed
            WATCHDOG.pop().cancel()
        try:
            support.load_canary(task_dir)
            support.sweep_output(out)
        except Exception:
            pass


if __name__ == "__main__":
    raise SystemExit(main())
