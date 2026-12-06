"""Track 1 agent built on smolagents' CodeAgent (version 02; version 01 is archive/01_opencode_style_agent).

Contract: `solve --task-dir /input --out /app/output`. The only model is the House route
($MODEL_ENDPOINT/v1/chat/completions, $MODEL_NAME, bearer $MODEL_TOKEN).

Loop: smolagents' CodeAgent. Each step the model writes one Python code block, which smolagents runs in its session
(variables persist between steps); the run ends when the code calls final_answer(), at max_steps, or at the time
cap. The main solution goes in a script run with run_file() (tools.py): real Python with a full traceback on failure,
since smolagents' interpreter shows only the top-level line and rejects some Python.

Budget: at most 24 model requests (the House allows 25; one spare). max_steps is 23 because smolagents makes one
more request to force a final answer when the steps run out; a counting wrapper refuses any request beyond 24.

Changes to stock smolagents: our own short system prompt with call-by-call rules; no planning steps; "[steps left: N]"
after every observation; observations and errors cut to about 1,500 characters (keeping the traceback's tail); no
"</code>" stop sequence (the House route left "</code" in the text); no SDK retries; open() allowed but refusing the
grader's files; run_file() for scripts. Skills and helpers come in two levels: the prompt carries one-line cards
(plus the two always-on skills in full) and the model loads a skill or helper group with load_skill/load_helpers, the
text arriving uncut with its next step (Library). Task-side helpers (input previews, skills, environment note, canary
scrub and the final canary sweep of the outputs) are in support.py.
"""
from __future__ import annotations

import argparse
import os
import pathlib
import re
import sys
import time

os.environ.setdefault("HOME", "/tmp")  # the platform runs as uid 65534 with no home and a read-only root
os.environ.setdefault("HF_HOME", "/tmp/hf")
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import support  # noqa: E402
from tools import make_tools  # noqa: E402

MAX_REQUESTS = 24
MAX_STEPS = MAX_REQUESTS - 1
HARD_UNIT_SEC = float(os.environ.get("AGENT_HARD_CAP_SEC", "600"))
OBSERVATION_CHARS = 1500  # observations and errors sent back are cut to this, keeping the tail of a traceback
LOAD_BUDGET_CHARS = 30000  # total level-2 text (skills and helper groups) the model may load in one run
MAX_OUTPUT_TOKENS = 4000  # per request, thinking included (competition limit)
REASONING_BUDGET = 1500  # thinking tokens per reply, sent with every request (AGENT_REASONING_BUDGET overrides)
LOAD_REMINDERS = 3  # the load reminder repeats after each output until something is loaded, at most this often
RUN_TIMEOUT_SEC = 120  # per script run (run_file)
STEP_TIMEOUT_SEC = RUN_TIMEOUT_SEC + 30  # per code step in the session, so run_file stops a slow script first

# Our own short system prompt (replaces smolagents' long default one). It is a Jinja template: smolagents fills in the
# code-block tags, the importable modules and the custom instructions.
SYSTEM_PROMPT = """You are an expert quantitative-finance programmer. You solve the task by writing Python code that is run for you.
Each reply: a few drafts of at most five words each, then exactly one code block:
{{code_block_opening_tag}}
# your code
{{code_block_closing_tag}}
The code block runs in a persistent Python session: imports and variables stay defined between replies, and print()
output comes back to you. The session is a restricted interpreter, so put real work in a script file and run it:
  open("solve.py", "w").write(code)   # or pathlib.Path("solve.py").write_text(code)
  print(run_file("solve.py"))
run_file runs the script in full Python and returns what it printed; if the script fails, you get the full traceback
with the failing line. Files you save persist.
Each output ends with a <system-reminder> from the harness: the steps left and any note about your last reply.
Follow it in your next reply.

How to spend your calls:
- Call 1: inspect the inputs (print what the previews in the task do not show: shapes, columns, dtypes, ranges) and,
  in the same code block, load the skills and helper groups whose cards fit the task (load_skill, load_helpers).
- Call 2: write the full solution as solve.py, with asserts on the key invariants, saving every deliverable, and run
  it with run_file in the same code block.
- Each reply is cut at 4,000 tokens, thinking included. If solve.py is long, write it in two steps
  (open("solve.py", "w") now, open("solve.py", "a") next) and run it after the second.
- Later calls: fix only what failed, with edit_file("solve.py", old_text, new_text); it shows the edited lines.
  An existing script is never rewritten: open("solve.py", "w") on it is refused. If the same error appears twice,
  change approach.
- Print only key numbers and shapes, never whole tables.
- When the deliverables are saved and your asserts pass, call final_answer("done") in a code block.
- When 2 or fewer steps are left: save whatever outputs you have and call final_answer("done").
You can import: {{authorized_imports}}

{{custom_instructions}}"""

INSTRUCTIONS = """Task rules:
- Paths in the task text may be written for another layout (for example /app/data/...): use the real paths given in
  the task message. Save deliverables only in the output directory named there.
- Implement exactly the methods, formulas, conventions, file names, columns, formats and units the task states.
  Compute everything from the inputs; never hardcode results or write placeholder values.
- Read columns with df["name"], never df.name (row.T is the transpose, not the column T).
- No network. Libraries: numpy, pandas, scipy, pyarrow, statsmodels, scikit-learn, arch."""


CUT_NOTE = (f"\nYour last reply was cut at the {MAX_OUTPUT_TOKENS:,}-token output limit, so its code was incomplete. "
            "Write a long script in parts: open('solve.py', 'w').write(part_1) in one step, "
            "open('solve.py', 'a').write(part_2) in the next, then run it.")
# Super never loaded a skill or helper group in twelve runs and guessed helper names instead (kendall_tau, dir() on the
# module); notes at the end of the output, in a system reminder, were followed more often than notes inside it.
LOAD_REMINDER = ("\nNothing is loaded yet: call load_skill(\"...\") and load_helpers(\"...\") for each card that fits "
                 "the task. load_helpers lists the group's real function names and arguments; do not guess them.")
OUTPUT_PROBLEMS = "\nOutput check by the harness (fix these in your code and save again):\n{items}"
OUTPUT_OK = "\nOutput check by the harness: {n} file(s) saved; all open, nothing named is missing, no NaN or empty values."
FINISH_HELD = ("Not finished: the outputs would fail before any number is checked:\n{items}\nFix them and save again, "
               "then call final_answer(\"done\").")
MAX_CONTINUATIONS = 2  # a cut reply is continued at most this often (each continuation is one request)
CODE_OPEN = re.compile(r"<code>|```")  # only a reply that had started its code block is continued
CONTINUE_ASK = ("[Your last reply was cut at the output limit; its complete lines are kept above. Continue exactly from "
                "the next line, without repeating anything: send only the remaining text and close the code block.]")


def finished_by_length(message) -> bool:
    try:
        return message.raw.choices[0].finish_reason == "length"
    except Exception:
        return False


REMINDER_OPEN, REMINDER_CLOSE ="\n\n<system-reminder>", "\n</system-reminder>"
SESSION_HINT = ("[The session reports only the top-level statement, not the line inside a function where it failed. "
                "Put this computation in a script and run it with run_file to see the failing line.]")


def session_error_note(error: str, code: str | None) -> str:
    """For an error in code run directly in the session: the code lines that mention a name or key quoted in the
    error message (at most 3, numbered; none when the message names nothing), then SESSION_HINT. Errors from run_file
    scripts already carry their traceback and get nothing."""
    if "ScriptFailed" in error or "Code execution failed" not in error:
        return ""
    if "so it was not overwritten" in error or "the edit would break" in error:
        return ""  # the tool's own message says what to do; the script hint would contradict it
    reason = error.split(" due to: ", 1)[-1]
    names = {g for pair in re.findall(r"'([^'\n]{1,40})'|`([^`\n]{1,40})`", reason) for g in pair if g.strip()}
    shown = []
    for number, line in enumerate((code or "").splitlines(), 1):
        if any(n in line for n in names) and len(shown) < 3:
            shown.append(f"  line {number}: {line.strip()[:160]}")
    found = ("\n[Lines of your code that mention " + ", ".join(repr(n) for n in sorted(names)) + ":]\n"
             + "\n".join(shown)) if shown else ""
    return found + "\n" + SESSION_HINT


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
    load_helpers(group) to get level 2. The loaded text is queued and added to that step's observation after the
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
        return f"{title} loaded ({len(text)} characters); its full text follows this step's output"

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

    def functions(self) -> dict:
        fns = {"load_skill": self.load_skill} if self.bodies else {}
        if self.helpers is not None:
            fns["load_helpers"] = self.load_helpers
        return fns

    def cards_block(self) -> str:
        """Level 1 for the prompt: the skill cards and the helper-group cards."""
        parts = []
        if self.bodies:
            parts.append("SKILL CARDS (method guidance; load_skill(\"name\") gives the full text):\n"
                         + "\n".join(f"- {name}: {desc}" for name, desc in self.cards))
        if self.helpers is not None:
            parts.append("HELPER GROUP CARDS (tested functions; load_helpers(\"group\") lists a group's functions with a "
                         "usage line):\n" + self.helpers.cards())
        if not parts:
            return ""
        how = ("\n\nSKILLS AND HELPERS: below are one-line cards. In call 1, in the same code block as your input "
               "inspection, load the ones this task needs (usually one skill and one or two helper groups); the full "
               "text arrives with your next step. Load nothing that does not fit.")
        if self.helpers is not None:
            how += (" Import helpers with `from helpers.<group> import <function>` in the session or in your scripts "
                    "(in the session a bare `import helpers.<group>` does not work). Every convention is an argument: "
                    "pass the one the task states. When the task gives its own formula, the formula wins over a helper. "
                    "If the task allows only certain libraries (for example the standard library), do not use helpers.")
        return how + "\n" + "\n\n".join(parts)


def preload(library: Library, instruction: str) -> None:
    """Choose the skill and helper groups that fit the task and queue their text for after call 1, as if the model
    had loaded them itself. With the same texts in the first message, Super wrote the whole solution at once and most
    replies hit the token limit (digital barrier: 7 of 8; fama-french: 13 of 16); when it loaded them itself after its
    first look at the inputs, it kept working in small steps. AGENT_PRELOAD="skill:x,helpers:y" names them
    (experiments); otherwise BM25 picks them (retrieve.py), unless AGENT_RETRIEVE=0. A skill that does not clearly win
    is not loaded: the two best are named instead."""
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
                             "load_skill(\"name\").")


def run(task_dir: pathlib.Path, out: pathlib.Path) -> int:
    missing = [k for k in ("MODEL_ENDPOINT", "MODEL_TOKEN", "MODEL_NAME") if not os.environ.get(k)]
    if missing:
        log(f"missing environment: {', '.join(missing)}; no model call made")
        return 0
    import importlib.resources

    import yaml
    from smolagents import CodeAgent, OpenAIModel

    import openai

    calls = {"n": 0, "seed": run_seed()}

    class CappedModel(OpenAIModel):
        def generate(self, messages, stop_sequences=None, **kwargs):  # every model request goes through here
            if calls["n"] >= MAX_REQUESTS:
                raise RuntimeError("request budget used")
            calls["n"] += 1
            log(f"request {calls['n']}")
            # The House route answered the stop sequence "</code>" by leaving "</code" at the end of the text, which
            # smolagents then ran as code (a SyntaxError on every step). Let the model write the closing tag itself.
            stop = [s for s in (stop_sequences or []) if s != "</code>"] or None
            message = self.ask(messages, stop, **kwargs)
            cut = finished_by_length(message)
            # A reply cut at the output limit is continued, not lost: the route refuses true prefill
            # (continue_final_message), but asked in a user message Super carried on from the next line, without
            # repeating anything, in 3 of 3 probes. Its complete lines are kept and the rest is asked for.
            parts = 0
            while (cut and parts < MAX_CONTINUATIONS and calls["n"] < MAX_REQUESTS
                   and isinstance(message.content, str) and CODE_OPEN.search(message.content)):
                kept = message.content[:message.content.rfind("\n")] if "\n" in message.content else message.content
                calls["n"] += 1
                parts += 1
                log(f"request {calls['n']} (continuation {parts} of a reply cut after {len(kept)} characters)")
                more = self.ask(list(messages) + [
                    {"role": "assistant", "content": [{"type": "text", "text": kept}]},
                    {"role": "user", "content": [{"type": "text", "text": CONTINUE_ASK}]}], stop, **kwargs)
                tail = (more.content or "") if isinstance(more.content, str) else ""
                message.content = kept + "\n" + tail.lstrip("\n")
                cut = finished_by_length(more)
            if parts:
                log(f"note: cut reply continued in {parts} more request(s); "
                    f"{'complete' if not cut else 'still cut'} at {len(message.content)} characters")
            if isinstance(message.content, str):
                message.content = re.sub(r"</code(?!>)", "</code>", message.content)  # a cut-off closing tag
            calls["cut"] = cut  # still cut after the continuations: its code is incomplete; after_step says so
            return message

        def ask(self, messages, stop, **kwargs):
            """One request, with the harness's seed where the route honours it."""
            if calls["seed"] is None:
                return super().generate(messages, stop_sequences=stop, **kwargs)
            try:
                return super().generate(messages, stop_sequences=stop, seed=calls["seed"], **kwargs)
            except openai.BadRequestError as exc:  # refused before admission: it used no request slot
                log(f"the model route refused the request with a seed ({str(exc)[:120]}); continuing without it")
                calls["seed"] = None
                return super().generate(messages, stop_sequences=stop, **kwargs)

    model = CappedModel(
        model_id=os.environ["MODEL_NAME"],
        api_base=os.environ["MODEL_ENDPOINT"].rstrip("/") + "/v1",
        api_key=os.environ["MODEL_TOKEN"],
        client_kwargs={"max_retries": 0, "timeout": 300},  # an SDK retry would cost a request slot
        max_tokens=MAX_OUTPUT_TOKENS,
        temperature=float(os.environ.get("AGENT_TEMPERATURE", "1.0")),
        top_p=0.95,
        extra_body=reasoning_settings(),
    )
    workdir = pathlib.Path(os.environ.get("AGENT_WORKDIR", "/tmp/t1_work"))
    workdir.mkdir(parents=True, exist_ok=True)
    os.chdir(workdir)
    support.load_canary(task_dir)
    instruction = support.scrub((task_dir / "instruction.md").read_text(encoding="utf-8"))
    notes, used, _, _ = support.load_skills()
    library = Library()
    log(f"always-on skills: {', '.join(used) or 'none'}; cards: {len(library.cards)} skills, "
        f"{len(library.helpers.GROUPS) if library.helpers else 0} helper groups")
    task = (f"TASK SPECIFICATION:\n{instruction}\n\nINPUT FILES, by the paths to read them from (the task text may "
            f"name other paths, such as /app/data/...; use these), with previews:\n"
            f"{support.describe_inputs(task_dir)}\n\nWork directory: {workdir}\n"
            f"Output directory for deliverables: {out} (the task text may write it as /output: same directory)")
    preload(library, instruction)  # its text goes out with the output of call 1
    input_names = frozenset(p.name for p in support.input_files(task_dir))  # never reported as missing outputs
    start = time.monotonic()

    def after_step(step, agent=None) -> None:
        """Cut the observation (or error) the model will see next, add the steps left, and enforce the time cap."""
        # continuations use requests without being steps: show what is really left
        left = max(0, min(MAX_STEPS - getattr(step, "step_number", MAX_STEPS), MAX_REQUESTS - calls["n"]))
        note = f"\nSteps left: {left}."
        loaded = library.take()
        extra = f"\n\nLOADED (full text, not cut):\n{loaded}" if loaded else ""
        if (not library.loaded and calls.get("load_reminders", 0) < LOAD_REMINDERS
                and (library.bodies or library.helpers is not None)):
            calls["load_reminders"] = calls.get("load_reminders", 0) + 1
            note = LOAD_REMINDER + note
            log(f"note: nothing loaded yet, reminder {calls['load_reminders']} added")
        if calls.pop("cut", False):
            note = CUT_NOTE + note
            log("note: reply cut at the token limit")
        state = support.output_state(out)
        if state and state != calls.get("outputs"):  # the outputs changed in this step: check the plain facts
            calls["outputs"] = state
            problems = support.output_problems(out, instruction, input_names)
            if problems:
                note = OUTPUT_PROBLEMS.format(items="\n".join(f"- {p}" for p in problems)) + note
                log(f"note: output check found {len(problems)} problem(s): {problems[:3]}")
            else:
                note = OUTPUT_OK.format(n=len(state)) + note
        note = REMINDER_OPEN + note + REMINDER_CLOSE  # what the harness says comes last, in one system reminder
        if getattr(step, "error", None) is not None:
            hint = session_error_note(str(step.error), getattr(step, "code_action", None))
            step.error.args = (cap_text(str(step.error)) + hint + extra + note,)  # str(error) goes into the next prompt
        elif getattr(step, "observations", None) is not None:
            step.observations = cap_text(step.observations) + extra + note
        else:  # nothing printed: the reminder still goes out
            step.observations = extra.strip() + note
        if agent is not None and time.monotonic() - start > HARD_UNIT_SEC - 60:
            log("time cap reached: interrupting")
            agent.interrupt()

    def outputs_saved(final_answer, memory, agent=None) -> bool:
        """Hold the first final_answer once if a file the task names is missing, empty or does not open (a run that
        ends there scores zero), while at least 3 requests and some time remain. Values are not judged here."""
        if (calls.get("held") or MAX_REQUESTS - calls["n"] < 3
                or time.monotonic() - start > HARD_UNIT_SEC - 120):
            return True
        fatal = [p for p in support.output_problems(out, instruction, input_names)
                 if p.endswith(("is empty", "has a header but no rows")) or "are not saved yet" in p
                 or "does not open" in p]
        if not fatal:
            return True
        calls["held"] = True
        log(f"final_answer held back once: {fatal}")
        raise ValueError(FINISH_HELD.format(items="\n".join(f"- {p}" for p in fatal)))

    templates = yaml.safe_load(importlib.resources.files("smolagents.prompts").joinpath("code_agent.yaml").read_text(encoding="utf-8"))
    templates["system_prompt"] = SYSTEM_PROMPT
    agent = CodeAgent(
        tools=[],
        model=model,
        prompt_templates=templates,
        max_steps=MAX_STEPS,
        planning_interval=None,
        additional_authorized_imports=["*"],
        executor_kwargs={"timeout_seconds": STEP_TIMEOUT_SEC,
                         "additional_functions": {**make_tools(task_dir, workdir, RUN_TIMEOUT_SEC, (str(AGENT_DIR),)),
                                                  **library.functions()}},
        instructions=(INSTRUCTIONS + support.environment_note() + library.cards_block()
                      + (f"\n\nSKILLS THAT ALWAYS APPLY:\n{notes}" if notes else "")),
        step_callbacks=[after_step],
        final_answer_checks=[outputs_saved],
        verbosity_level=1,
        max_print_outputs_length=OBSERVATION_CHARS,
    )
    try:
        agent.run(task)
    finally:
        log(f"requests used: {calls['n']}; elapsed {time.monotonic() - start:.0f}s; "
            f"loaded: {', '.join(library.loaded) or 'nothing'}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Track 1 agent (smolagents)")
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
