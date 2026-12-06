"""Track 1 agent, version 05 (experimental): version 04 with NATIVE TOOL CALLING instead of code in the text.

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
import json
import os
import pathlib
import sys
import time

os.environ.setdefault("HOME", "/tmp")  # the platform runs as uid 65534 with no home and a read-only root
os.environ.setdefault("HF_HOME", "/tmp/hf")
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import support  # noqa: E402
import tools as toolbox  # noqa: E402

MAX_REQUESTS = 24
HARD_UNIT_SEC = float(os.environ.get("AGENT_HARD_CAP_SEC", "600"))
OBSERVATION_CHARS = 1500  # tool results sent back are cut to this, keeping the tail of a traceback
LOAD_BUDGET_CHARS = 30000  # total level-2 text (skills and helper groups) the model may load in one run
MAX_OUTPUT_TOKENS = 4000  # per request, thinking included (competition limit)
REASONING_BUDGET = 1500  # thinking tokens per reply, sent with every request (AGENT_REASONING_BUDGET overrides)
LOAD_REMINDERS = 3  # the load reminder repeats after each output until something is loaded, at most this often
RUN_TIMEOUT_SEC = 120  # per script run (run_file)
SILENT_REPLIES = 2  # this many replies in a row without a tool call end the run

SYSTEM_PROMPT = """You are an expert quantitative-finance programmer. You solve the task by writing Python scripts and running them, using the tools you are given.
Act only through tool calls. One reply may hold several tool calls; they run in order.
Scripts run in full Python with the work directory as the current directory; there is no interactive session, so
each script reads its inputs and saves what a later script needs. Files you write persist. If a script fails, you
get its traceback with the failing line.
Each tool result ends with a <system-reminder> from the harness: the steps left and any note about your last reply.
Follow it in your next reply.

How to spend your calls:
- Call 1: inspect the inputs with a small script, write_file("inspect_inputs.py", code, run=true): print what the
  previews in the task do not show (shapes, columns, dtypes, ranges). In the same reply, load the skills and helper
  groups whose cards fit the task (load_skill, load_helpers).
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

CUT_NOTE = (f"\nYour last reply was cut at the {MAX_OUTPUT_TOKENS:,}-token output limit, so its tool call was "
            "incomplete and did not run. Write a long file in sections: write_file(\"solve.py\", part_1) in one reply, "
            "append_file(\"solve.py\", part_2, run=true) in the next.")
# Super never loaded a skill or helper group in twelve runs of version 02 and guessed helper names instead; notes at
# the end of the output, in a system reminder, were followed more often than notes inside it.
LOAD_REMINDER = ("\nNothing is loaded yet: call load_skill and load_helpers for each card that fits the task. "
                 "load_helpers lists the group's real function names and arguments; do not guess them.")
NO_CALL_NOTE = ("\nYour last reply had no tool call, so nothing ran. Act with a tool call (for example write_file with "
                "run=true), or call final_answer when the deliverables are saved.")
REMINDER_OPEN, REMINDER_CLOSE = "\n\n<system-reminder>", "\n</system-reminder>"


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
        "Python and its output (or its traceback) is returned, so writing and running cost one call. An existing "
        "non-empty .py file is never overwritten: change it with edit_file, or add to it with append_file.",
        {"path": PATH, "content": {"type": "string", "description": "The full text of the file."}, "run": RUN},
        ["path", "content"]),
    "append_file": _fn(
        "append_file",
        "Append content to the end of a file (created if missing). Use it to write a long script in sections over "
        "several replies. With run=true and a .py file, the whole script is then run and its output returned.",
        {"path": PATH, "content": {"type": "string", "description": "The text to add at the end of the file."},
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


def as_bool(value) -> bool:
    return value.strip().lower() in {"true", "1", "yes"} if isinstance(value, str) else bool(value)


class Toolset:
    """Runs one tool call: returns the result text for the model and logs '[smol] tool <name> <path> <outcome>'."""

    def __init__(self, task_dir: pathlib.Path, workdir: pathlib.Path, library: Library) -> None:
        self.fns = toolbox.make_tools(task_dir, workdir, RUN_TIMEOUT_SEC, (str(AGENT_DIR),))
        self.library = library
        self.impl = {"write_file": self.fns["write_file"], "append_file": self.fns["append_file"],
                     "edit_file": self.fns["edit_file"], "run_file": self.fns["run_file"],
                     "read_file": self.fns["read_file"], "load_skill": library.load_skill,
                     "load_helpers": library.load_helpers, "final_answer": lambda answer="done": "Finished."}
        self.names = [n for n in TOOL_SPECS if not (n == "load_skill" and not library.bodies)
                      and not (n == "load_helpers" and library.helpers is None)]

    def specs(self) -> list[dict]:
        return [TOOL_SPECS[n] for n in self.names]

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
        run = as_bool(args.pop("run", False)) if name in {"write_file", "append_file", "edit_file"} else False
        if "replace_all" in args:
            args["replace_all"] = as_bool(args["replace_all"])
        fn = self.impl[name]
        target = str(args.get("path") or args.get("name") or args.get("group") or "-")
        try:
            inspect.signature(fn).bind(**args)
        except TypeError as exc:
            params = ", ".join(TOOL_SPECS[name]["function"]["parameters"]["properties"])
            log(f"tool {name} {target} error (bad arguments)")
            return f"ERROR: {name}({params}): {exc}"
        try:
            result = str(fn(**args))
        except REFUSALS as exc:
            log(f"tool {name} {target} refused: {str(exc)[:160]!r}")
            return f"REFUSED: {exc}"
        except Exception as exc:
            log(f"tool {name} {target} error ({type(exc).__name__}): {str(exc)[:160]!r}")
            return f"ERROR: {type(exc).__name__}: {exc}" if not isinstance(exc, toolbox.ScriptFailed) else f"ERROR: {exc}"
        if not run:
            log(f"tool {name} {target} ok")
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
        log(f"tool {name} {target} ok; run ok")
        return f"{result}\n--- output of {pathlib.Path(target).name} ---\n{output}"


def run(task_dir: pathlib.Path, out: pathlib.Path) -> int:
    missing = [k for k in ("MODEL_ENDPOINT", "MODEL_TOKEN", "MODEL_NAME") if not os.environ.get(k)]
    if missing:
        log(f"missing environment: {', '.join(missing)}; no model call made")
        return 0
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
    toolset = Toolset(task_dir, workdir, library)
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
    start = time.monotonic()
    state = {"load_reminders": 0, "silent": 0}

    def closing(cut: bool, no_call: bool) -> str:
        """What follows this step's results: the loaded text in full, then one system reminder."""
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
        return extra + REMINDER_OPEN + note + REMINDER_CLOSE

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
                messages.append({"role": "user", "content": closing(cut, no_call=True).lstrip("\n")})
                continue
            state["silent"] = 0
            history_calls, results, finished = [], [], False
            for i, tc in enumerate(tool_calls):
                call_id = tc.id or f"call_{calls['n']}_{i}"
                name, raw = tc.function.name, tc.function.arguments
                try:  # the route parses the history's arguments as JSON: a cut call goes back as {}
                    json.loads(raw or "{}")
                    history_raw = raw or "{}"
                except ValueError:
                    history_raw = "{}"
                history_calls.append({"id": call_id, "type": "function",
                                      "function": {"name": name, "arguments": history_raw}})
                if finished:
                    log(f"tool {name} - skipped (after final_answer)")
                    results.append((call_id, "Not run: final_answer came first."))
                    continue
                results.append((call_id, cap_text(toolset.call(name, raw))))
                finished = finished or name == "final_answer"
            assistant["tool_calls"] = history_calls
            messages.append(assistant)
            if finished:
                break
            tail = closing(cut, no_call=False)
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
        try:
            support.load_canary(task_dir)
            support.sweep_output(out)
        except Exception:
            pass


if __name__ == "__main__":
    raise SystemExit(main())
