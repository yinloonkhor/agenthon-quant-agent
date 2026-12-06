"""Track 1 agent built on smolagents' CodeAgent (version 02; version 01 is archive/01_opencode_style_agent).

Contract: `solve --task-dir /input --out /app/output`. The only model is the House route
($MODEL_ENDPOINT/v1/chat/completions, $MODEL_NAME, bearer $MODEL_TOKEN).

Loop: smolagents' CodeAgent. Each step the model writes one Python code block, which smolagents runs in its session
(variables persist between steps); the run ends when the code calls final_answer(), at max_steps, or at the time
cap. The main solution goes in a script run with run_file() (tools.py): real Python with a full traceback on failure,
since smolagents' interpreter shows only the top-level line and rejects some Python.

Budget: at most 24 model requests (the House allows 25; one spare). max_steps is 23 because smolagents makes one
more request to force a final answer when the steps run out; a counting wrapper refuses any request beyond 24.

Changes to stock smolagents: our own short system prompt with call-by-call rules; no planning steps; "[requests left: N]"
after every observation; observations and errors cut to about 1,500 characters (keeping the traceback's tail); no
closing-fence stop sequence (code comes in a markdown python block, the mini-swe-agent style Nemotron trained
on; replies in other forms are converted or answered with a note that names what was wrong); no SDK retries; open() allowed but refusing the
grader's files; run_file() for scripts. Skills and helpers come in two levels: the prompt carries one-line cards
(plus the two always-on skills in full) and the model loads a skill or helper group with load_skill/load_helpers, the
text arriving uncut with its next step (Library). A long code block that needs nothing from the session runs as a
script with run_file (ScriptingExecutor). The run goes through phases, UNDERSTAND (call 1), BUILD (solve.py),
VERIFY (a separate verify.py printing PASS/FAIL per requirement; fix and recheck) and FINISH, tracked by the harness
from the run_file calls and the output folder (Phases); a [Phase: ...] line after every output says what to do next,
and entering VERIFY brings the task text and the model's call-1 requirements again. final_answer is held once if the
outputs would fail before any number is checked, and (the finish gate, after the DeepSeek harness's turn-stopping
hooks) up to twice while verify.py has not passed on the current outputs and requests remain. Task-side helpers (input
previews, skills, environment note, canary scrub and the final canary sweep of the outputs) are in support.py.
"""
from __future__ import annotations

import argparse
import json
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
REASONING_BUDGET = 1500  # thinking cap sent with every request (AGENT_REASONING_BUDGET overrides, 0 sends none): on
#                          FX, Super twice thought for all 4,000 tokens and wrote nothing
RUN_TIMEOUT_SEC = 120  # per script run (run_file)
STEP_TIMEOUT_SEC = RUN_TIMEOUT_SEC + 30  # per code step in the session, so run_file stops a slow script first
AUTO_SCRIPT_LINES = 40  # a self-contained code block at least this long runs as a script with run_file
MAX_HOLDS = 3  # final_answer is held at most this often in one run, whatever the reasons
FINISH_GATE_LEFT = 4  # the finish gate holds final_answer only while at least this many requests remain

# Our own short system prompt (replaces smolagents' long default one). It is a Jinja template: smolagents fills in the
# code-block tags, the importable modules and the custom instructions.
SYSTEM_PROMPT = """# Role
You are an expert quantitative-finance programmer. You solve one task by writing Python code that is run for you.

# Reply format (every reply)
Write `Thought:` with 1 to 4 short sentences, then exactly one ```python code block, then nothing else. For
example:
Thought: Load the skill and helpers whose cards match, then inspect the inputs.
```python
load_skill("<the skill whose card matches the task>")      # load first: a later error stops the block
load_helpers("<each helper group whose card matches>")
import pandas as pd
df = pd.read_csv("<an input file from the task message>")
print(df.shape, df.columns.tolist())
```
- One code block per reply, and only code inside it: write remarks as # comments. Prose inside the code stops the
  whole block from running, and anything after the block is dropped.
- Never reply in JSON or with tool calls: always Thought: and then one ```python block, also after an error.
- An output may hold [Warning: ...] lines. They come from the harness, not from your code, and are about your last
  reply: act on every warning in your next reply, before anything else (in past runs, ignored warnings led to the
  same cut or error again and again, and most replies were lost). The phase line reminds you of them.

# Environment
- Your code runs in a persistent, restricted Python session: imports and variables stay defined between replies, and
  print() output comes back to you, cut to about 1,500 characters. Exception: a long block that uses nothing from
  the session and saves a deliverable (or prints PASS/FAIL checks) runs as a script, and its variables are not kept.
- Put real work in a script and run it in full Python:
  open("solve.py", "w").write(code)
  print(run_file("solve.py"))
  The result ends with [exit code, seconds, log file]; a failure shows the traceback with the failing line. Read more
  of a long output with open("logs/run_3.log").read()[a:b].
- Keep code you may rerun in files (solve.py, verify.py) and fix it with edit_file("solve.py", old_text, new_text).
  Resending a 200-line script costs about a minute of your 9-minute budget and risks the 4,000-token cut; an edit
  takes seconds. Code typed into the session is not saved, so every rerun would mean resending all of it.
- Do not run long computations directly in the session or with your own subprocess: a session error shows one
  statement, not a traceback.
- Each reply is cut at 4,000 tokens (about 12,000 characters), thinking included, and a cut reply is not run. Keep
  each reply under about 100 lines of code (8,000 characters). That is enough: a complete, compact solution to most
  tasks is 30 to 80 lines (2,000 to 6,000 characters). A longer solution is written in sections (BUILD below).
- Write compact code: comments at most one line per quantity or step, no comment blocks or banners (comments were a
  third of the code in replies that hit the length limit), no repeated helpers. Build each output as one dict or
  DataFrame and save it with one small helper you define, save(name, obj). Print a few key numbers, never whole
  outputs or tables.
- No network.

# Workflow
The run has phases. After each output, a [Phase: ...] line says which phase you are in and what to do next.
1. UNDERSTAND (call 1, MUST): load every matching skill and helper group, inspect the inputs (shapes, columns,
   dtypes, ranges the previews do not show), and write the task's requirements as # comments, one short line each (at
   most about 15): the output or field, the task's phrase, how you will check it. Call 1 writes no solution code:
   the skill texts and the input facts arrive with its output, and solve.py needs both (in past runs a full solution
   sent in call 1 was cut three times in a row and nothing was loaded).
2. BUILD: write solve.py section by section, one section per reply, and run it after each: the first section (the
   inputs and the first outputs) with open("solve.py", "w"), each next section (the next outputs) appended with
   open("solve.py", "a"); a later section uses the earlier sections' variables, and every section saves what it
   computed (for one JSON file, add the section's keys to the same dict and save the dict again). A short solution is
   one section. Fix a section with edit_file, never by resending solve.py (the best past run fixed its errors with
   four small edits; the worst runs resent the whole script after every error and lost most replies to the length
   limit). Where a loaded helper computes a quantity the task asks for, call it with the task's conventions; where the
   task gives its own recipe, follow the recipe and print your number next to the helper's.
   Check a helper's sign convention (returns or losses) before comparing. If the task limits the libraries (for
   example to the standard library), solve.py uses only those; helpers may still serve as checks in verify.py. Print
   a few key numbers per output and compare them with their usual size. Work from first principles: above each of
   the 3 to 5 core quantities (only those), write its definition as one short # comment line (what it measures, as a
   probability, expectation, rate or price), derive the formula from it, and print one property the definition
   implies. solve.py never stops on a check (no assert): checks that can fail belong in verify.py, so solve.py always
   saves its outputs. If the same error appears twice, change approach.
3. VERIFY: once the deliverables are saved, the VERIFY INSTRUCTIONS arrive: follow them (a saved verify.py of under
   8,000 characters printing tagged PASS/FAIL lines; on any FAIL, fix solve.py with edit_file, rerun it, then rerun
   verify.py).
4. FINISH: when verify.py passes every check on the current outputs and you have reviewed the checks (when the
   phase line asks for that review), call final_answer("done"). With 3 or fewer requests left, save what you have
   and call final_answer("done").

# Done means
Every deliverable the task names is saved in the task's shape, every number is computed from the inputs by the
task's methods (nothing typed in, no placeholder), and verify.py passed after the last change to the outputs. Calling
final_answer before that is a failing result, unless 3 or fewer requests remain.

{{custom_instructions}}"""

INSTRUCTIONS = """# Task rules
- Implement exactly the methods, formulas, conventions, file names, columns, formats and units the task states, even
  if another choice seems better.
- Paths in the task text may be written for another layout (for example /app/data/...): use the real paths given in
  the task message. Save deliverables only in the output directory named there.
- Read columns with df["name"], never df.name (row.T is the transpose, not the column T).
- Libraries: numpy, pandas, scipy, pyarrow, statsmodels, scikit-learn, arch."""


HOW_TO_LOAD = """Load before acting: in call 1, call load_skill and load_helpers for every skill and helper group whose card
matches the task. Load all that apply (usually one skill and one or two helper groups). The cards are summaries only:
do not guess a skill's instructions or a helper's arguments from its card. Both functions are already defined in the
session: call them directly, never import them.

Put the load calls first in the block, before reading any file. The full texts arrive with your next output. To use a
helper, import and call it in solve.py: from helpers.<group> import <function>.
Matches (pick by the task, never by this list's order):
  VaR, ES, tail or credit risk  -> load_skill("risk-measurement");    load_helpers("risk")
  option pricing or Greeks      -> load_skill("derivatives-pricing"); load_helpers("options")
  bond curve or bootstrapping   -> load_skill("fixed-income");        load_helpers("fixed_income")
  strategy backtest, Sharpe     -> load_skill("backtesting");         load_helpers("performance")
  SEC filings                   -> load_skill("sec-filings");         load_helpers("sec")
  FX forwards, crosses, options -> load_skill("fixed-income");        load_helpers("fx")
Every convention is an argument: pass the one the task states. A library limit in the task (for example "use only
the standard library") applies to solve.py only: still load the matching skill (it is guidance text) and helper
groups, and use the helpers as checks in verify.py."""
CUT_REPLY = ("Thought: my reply hit the output-token limit and was cut.\n```python\n"
             "print('reply cut at the token limit: none of its code was run')\n```")
LOAD_REMINDER = ("\n[Warning: No skill or helper group is loaded yet. In your next code block, also call load_skill(\"...\") and "
                 "load_helpers(\"...\") for every card that matches the task: the cards are only summaries.{limit}]")
RESCUED_NOTE = ("\n[Your block stopped with an error before all its load calls ran; the harness ran them for you: "
                "{names}. Their full texts are above, after this output: do not load them again.]")
LIMIT_CLAUSE = (" The task's library limit applies to solve.py only: the skill is guidance text, and helpers serve as "
                "checks in verify.py.")
LOAD_REMINDERS = 3  # the load reminder repeats after each output until something is loaded, at most this often
PARSE_NOTE = ("\n[Warning: Your code could not be parsed as Python, so none of it ran. Usual causes: a thought or remark outside a "
              "# comment, or broken quotes or escapes inside a long string. Write a script as a triple-quoted string, "
              "script = r'''...''' (a raw string, so backslashes such as \\n reach the file unchanged), then "
              "open('solve.py', 'w').write(script) for the solution, or verify.py for checks.]")
SYNTAX_NOTE = ("\n[Warning: Python syntax error at line {number} of your code: {line}\nNone of the block ran. Fix that line (and "
               "the bracket or quote it pairs with, named in the error): in a saved file with edit_file; for code "
               "typed into the session, save the corrected code as a file (solve.py for the solution, verify.py for "
               "checks) and run it with run_file, so later fixes are edits. If the line is a remark, make it a # "
               "comment.]")
NO_BLOCK = ("No Python code block was found in your reply, so nothing ran. {why} Write Thought: and then your "
            "code in one ```python block, for example:\nThought: Run the script.\n```python\n"
            "print(run_file(\"solve.py\"))\n```")
NO_BLOCK_WHY = {
    "json": "You replied with a JSON object; do not use JSON.",
    "tool": "You wrote a tool call; there are no tools to call, only Python code to run.",
    "language": "Your code block is marked as {lang}; only Python blocks run.",
    "prose": "Your reply had no code. Every reply needs one code block, even to finish.",
    "answer": ("Your reply was the results themselves, typed as JSON. Every value must be computed by code from the "
               "inputs, never typed in: write solve.py that computes them and saves the output files, then run it."),
}
NO_BLOCK_REPLY = ("Thought: {thought}\n```python\n"
                  "# My reply held no code block ({what}, {chars} characters), so nothing ran.\n"
                  "print('reply without a code block: nothing was run')\n```")
NO_BLOCK_WHAT = {"answer": "I typed the results as JSON instead of computing them",
                 "json": "I wrote a JSON object instead of a code block",
                 "tool": "I wrote a tool call", "language": "my code block was not Python",
                 "prose": "I wrote text only"}
FORMAT_NOTE = ("\n[Warning: Your reply was JSON, not the reply format; its code was taken out and run this time. Reply with "
               "Thought: and then one ```python block, never JSON.]")
CUT_NOTE = (f"\n[Warning: Your last reply was cut at the {MAX_OUTPUT_TOKENS:,}-token output limit after {{chars:,}} characters, "
            "so none of its code ran and nothing from it was saved. A reply holds about 12,000 characters, thinking "
            "included: send at most about 8,000, and write compactly (no comment blocks, banners or repeated code). If "
            "the code is already in a saved file, change only what is needed with edit_file(path, old_text, "
            "new_text). Otherwise write it in sections that each run: this reply open(path, 'w').write(section_1) with "
            "the inputs and the first outputs, and run it; each next reply open(path, 'a').write(next_section) with "
            "the next outputs (or the remaining checks, for verify.py), and run it again.]")
RESENT_NOTE = ("\n[Warning: This reply resent {lines} lines of code you had already sent ({share:.0%} of it), about {chars:,} "
               "characters. {saved}A resend uses a whole reply and risks the 4,000-token cut (one run lost 8 of 24 "
               "replies that way).]")
RESENT_REWROTE = ("It rewrote {file} in full: from now on change {file} with edit_file(\"{file}\", old_text, new_text) "
                  "and rerun it, instead of writing the whole file again. ")
RESENT_OTHER = "Change saved code with edit_file(path, old_text, new_text) instead of sending it again. "
SESSION_HINT = ("[The session shows one statement, not a full traceback: put longer work in solve.py and run it "
                "with run_file.]")
CUMSUM_NOTE = ("\n[Warning: {name} line {number} builds a CDF as a cumulative sum of density values: {line}\nThat is off "
               "by about one grid step and has no interpolation. Use the exact CDF (for a KDE, kde.integrate_box_1d or "
               "the average of the kernels' normal CDFs; helpers.risk.kde_var_es does this), and interpolate on the "
               "task's grid if it names one.]")
RANDOM_DRAWS = {"normal", "randn", "rand", "standard_normal", "standard_t", "uniform", "random", "random_sample",
                "binomial", "poisson", "exponential", "standard_exponential", "gamma", "beta", "lognormal",
                "standard_cauchy", "chisquare", "laplace", "multivariate_normal", "integers", "randint", "choice"}
DRAWS_NOTE = ("\n[Warning: {name} line {number} draws random numbers inside an expression: {line}\nThe arguments are drawn "
              "in the order written, which decides every sample. Draw each component in its own statement, in the "
              "order the task lists them (the first-listed component first), then combine.]")
SHORTCUT_HOLD = ("Not finished yet: the outputs were saved by {name}, which still holds a pattern flagged earlier "
                 "(below). If it is a shortcut, fix it in that script with edit_file, rerun it and rerun verify.py. If "
                 "it is what the task asks for, add a # comment on that line quoting the task (for example "
                 "# the task states an upper limit of 10); that clears the note. Then call final_answer('done').")
QUAD_NOTE = ("\n[Warning: {name} line {number} integrates to a finite bound: {line}\nIf the integral runs to infinity, "
             "pass np.inf (or -np.inf): a truncated tail changes the result.]")
MISSING_NAME_NOTE = ("\n[Warning: `{name}` was set in {block}, which ran as a separate script (a long block that saves files "
                     "runs as a script), so it is not in the session. Keep the computation in solve.py: add the code "
                     "that needs it as a next section, open(\"solve.py\", \"a\"), and run print(run_file(\"solve.py\")); "
                     "fix it with edit_file.]")
AUTO_SCRIPT_NOTE = ("[This block is long and uses nothing from the session, so it was saved as {name} and ran from "
                    "there with run_file (full Python, full traceback). Its variables are not kept in the session. "
                    "From now on change it with edit_file('{name}', old_text, new_text) and rerun it with "
                    "print(run_file('{name}')): do not send the whole block again.]\n")
# Phase lines: one is added after every output (Phases). The VERIFY instructions come once, uncut, with the task again.
LIBRARY_LIMIT = re.compile(r"\bonly\b[^.\n]{0,40}\blibrar|\bstandard[- ]librar|\bno (?:third[- ]party|external) "
                           r"(?:librar|packages)", re.I)
WARNING_FIRST = "First act on the [Warning: ...] above, in this next reply. Then: "
REQS_REMINDER = ("\n[Warning: Also list the task's requirements as # comments at the top of your next code block: one short "
                 "line per output file or key.]")
PHASE_BUILD = ("[Phase: BUILD] Write solve.py that computes and saves every deliverable in the output directory, and "
               "run it with run_file, section by section: one section per reply (under 8,000 characters), the first "
               "with open(\"solve.py\", \"w\"), each next one appended with open(\"solve.py\", \"a\"), and run after "
               "each. Above each of the 3 to 5 core quantities, write its definition as one short # comment line and "
               "print one property it implies; print a few key numbers per output and compare them with their usual "
               "size. Fix errors with edit_file, not by resending the script.")
VERIFY_INTRO = ("\n\nVERIFY INSTRUCTIONS. The deliverables are saved; now check them and do not trust solve.py. Reread "
                "the task specification and your requirements, repeated below.\n"
                "Save the checks as a file, open(\"verify.py\", \"w\").write(script), and run it with "
                "print(run_file(\"verify.py\")). Do not type the checks into the session: code there is not saved, "
                "so each rerun means resending the whole block (one run resent a 190-line check block four times, "
                "about 45 seconds each); a saved verify.py is fixed with edit_file and rerun with one line.\n"
                "Keep verify.py under 8,000 characters (about 100 lines; in past runs check scripts of 11,000 "
                "characters were cut four times in a row and never ran): define one helper, check(kind, ok, what), that prints the PASS or FAIL line below, "
                "check the core numbers and each named file, and cover a file's keys, columns or rows with a loop "
                "inside one check (its FAIL line names the failing ones), not one line each.\n"
                "verify.py reloads the saved files and prints one line per check, tagged with its kind: "
                "`PASS [kind] <requirement>` or `FAIL [kind] <requirement>: <what is wrong>`. Cover every kind; the "
                "run is finished only when [definition], [route] and [sanity] lines all pass:\n"
                "- [definition] first principles: check each core number against what it means, not against "
                "solve.py's formula: its definition as a probability, expectation, rate or price, tested directly on "
                "the data or a simulation (the share of losses above a true VaR is about 1 - alpha; an expected "
                "shortfall is the mean of the losses beyond (or at) the VaR, by the task's tail rule; a fitted curve "
                "reprices its input instruments; a price lies within its no-arbitrage bounds; the higher-rate currency "
                "trades at a forward discount), its limiting cases (zero volatility, zero time, a single period) and "
                "its units. Apply a definition to the quantity it defines: a true value, or an estimator on its own "
                "fitted model. An estimate from a finite sample, or from a model that does not match the data, is "
                "not expected to equal the true value;\n"
                "- [route] each core number recomputed by a different route than solve.py: first a function from "
                "the helper groups you loaded (listed below) that computes the same quantity, otherwise a library "
                "function solve.py did not use, numerical integration or a large simulation against a closed form, "
                "or a closed form against a numerical method (an integral to infinity uses np.inf, never a large "
                "finite bound). For simulated data, regenerate the samples in verify.py exactly as the task states "
                "(one call per statement, in the order the task lists them) and check that a saved number they "
                "imply, such as a historical quantile, matches. Retyping solve.py's formula is not a check;\n"
                "- [sanity] no placeholder or penalty value anywhere (1e10, -1e10, 999, NaN, infinity, a constant "
                "column), every fitted parameter converged and is not at its start value or a bound, and each output "
                "section has a sign, direction or magnitude check against its usual size;\n"
                "- [rule] every rule that relates outputs: one value never below another in every row, parts summing "
                "to a total, a value inside stated bounds, a choice made by the rule the task states;\n"
                "- [format] every file, key, column, type, unit and ordering the task names.\n"
                "Never widen a tolerance or bound to make a check pass: a check changes only when the task text or a "
                "definition shows it was wrong, and you quote that line in a # comment.\n"
                "verify.py only reads: it never writes to the output directory and never imports solve.py. On any "
                "FAIL, fix solve.py with edit_file, rerun solve.py, then rerun verify.py.")
HELPERS_FOR_VERIFY = ("\n\nHELPER GROUPS YOU LOADED (tested functions; in verify.py, import them "
                      "(from helpers.<group> import <function>) and compare the core saved numbers they can compute "
                      "with the helper's value under the task's conventions):")
NO_REQS = ("(Fewer than 3 requirements were listed in call 1: start verify.py by listing them as # comments, one per "
           "output file or key in the task's output section.)")
PHASE_VERIFY = {
    "none": ("[Phase: VERIFY] Save verify.py as the VERIFY INSTRUCTIONS say (a file, not code typed into the "
             "session; under 8,000 characters, with one check(kind, ok, what) helper and loops over keys and rows) "
             "and run it with print(run_file(\"verify.py\"))."),
    "crashed": ("[Phase: VERIFY] verify.py stopped with an error (see above). Print FAIL lines instead of raising, "
                "fix it with edit_file, and rerun it."),
    "no_lines": ("[Phase: VERIFY] verify.py printed no PASS/FAIL lines: print one line per requirement, `PASS ...` or "
                 "`FAIL ...: why`, and rerun it."),
    "changed": "[Phase: VERIFY] The outputs changed after the last verify.py run: rerun verify.py.",
    "fail": ("[Phase: VERIFY] verify.py reported:\n{lines}\nFind the root cause, fix solve.py with edit_file (do not "
             "rewrite it); for a missing output or key, append only the code that computes and saves it with "
             "open(\"solve.py\", \"a\"). Rerun solve.py, then rerun verify.py. Do not widen a tolerance or bound to make a check "
             "pass: change a check only if the task text or a definition shows it was wrong, and quote that line in a "
             "# comment."),
    "missing": ("[Phase: VERIFY] verify.py passed {count} checks but has no {missing} line. Add at least one of "
                "each to verify.py with edit_file (do not resend the whole script), for example:\n{examples}\n"
                "then rerun verify.py."),
    "review": ("[Phase: VERIFY] verify.py passed {count} checks. Now review the checks themselves as REVIEW YOUR "
               "CHECKS says: fix what is wrong or uncovered and rerun, or print REVIEW OK and call "
               "final_answer(\"done\")."),
    "pass": ("[Phase: FINISH] verify.py passed {count} checks on the current outputs{present}: call "
             "final_answer(\"done\")."),
}
SAVE_HINT = (" Your checks ran from {name}, not verify.py: save them as verify.py (edit_file can then fix them) "
             "and rerun that file, not a resent block.")
REVIEW_NOTE = ("\n\nREVIEW YOUR CHECKS. verify.py passes, but a check can be wrong too. Before finishing, review "
               "every check below against the task text:\n"
               "- Is it right? It tests what the task defines (the same formula, convention, sign, units and "
               "rounding), its expected value does not come from solve.py's own formula or output, and its tolerance "
               "is no looser than the task's precision. A check that would pass whatever the value is, is wrong.\n"
               "- Is anything uncovered? Every output file, key and column the task names is covered by a check of "
               "its value against its definition, not only of its existence (a loop over the keys inside one check "
               "counts).\n"
               "- Did solve.py depart from the task? Any place it approximates, subsamples the data, assumes a "
               "convention the task does not state, or skips part of the task.\n"
               "Print one line per finding: `WRONG <check>: why`, `UNCOVERED <output>` or `DEVIATION <what>`. An "
               "uncovered, empty or wrong output means solve.py is incomplete or wrong: fix solve.py first (adding a "
               "check alone leaves the output as it is) with edit_file, or append the code for a missing output with "
               "open(\"solve.py\", \"a\"), rerun it, then fix and rerun verify.py with edit_file. "
               "If you find nothing, print `REVIEW OK` and call final_answer(\"done\") in the same code block.\n\n"
               "YOUR CHECKS (all lines of the last verify run):\n{checks}\n\nYOUR REQUIREMENTS FROM CALL 1:\n{reqs}")
STRUCTURE_NOTE = ("\n[Warning: Saved structure differs from the task's JSON example: {items}. The tests read the outputs in the "
                  "example's shape: fix solve.py to save exactly that shape and rerun it.]")
EMPTY_NOTE = ("\n[Warning: Empty outputs: {items}. The task asks for values there: fill them in solve.py and rerun it; a check "
              "that loops over an empty output passes without testing anything.]")
STRAY_NOTE = ("[verify.py wrote {names} into the output directory; removed. verify.py only reads the outputs.]\n")
PHASE_LAST = "[Phase: FINISH] Few requests or little time left: save what you have and call final_answer(\"done\")."
VERIFY_HOLD = "Not finished: {why} The VERIFY phase comes before final_answer."
TASK_AGAIN_CHARS = 12000  # the task text repeated with the VERIFY instructions, uncut up to this length
REVIEW_MIN_LEFT = 5  # the review of the checks is offered only while at least this many requests remain
LATE_SEC = 150  # within this many seconds of the time cap: no holds, and the phase line says to finish
SMOL_RETRY = ("\nNow let's retry: take care not to repeat previous errors! If you have retried several times, try a "
              "completely different approach.\n")
LOG_NAME = re.compile(r"full output: (logs/run_\d+\.log)\]")
CHECK_LINE = re.compile(r"\b(?:PASS|FAIL)(?:ED)?\b")
FAIL_WORD, PASS_WORD = re.compile(r"\bFAIL(?:ED)?\b"), re.compile(r"\bPASS(?:ED)?\b")


REQUIRED_KINDS = ("definition", "route", "sanity")
MISSING_NOTICES = 2  # a missing check kind is asked for this many times, then no longer holds the run
KIND_EXAMPLES = {
    "definition": "print(('PASS' if <test> else 'FAIL') + ' [definition] <a saved value> agrees with what it means')",
    "route": "print(('PASS' if <test> else 'FAIL') + ' [route] <a saved value> recomputed another way matches')",
    "sanity": "print(('PASS' if <test> else 'FAIL') + ' [sanity] no NaN, infinity or placeholder value in <file>')",
}
CHECK_TAG = re.compile(r"\b(?:PASS|FAIL)(?:ED)?\b\W{0,3}\[([A-Za-z]+)\]")


def check_kinds(text: str) -> set[str]:
    """The [kind] tags of the PASS/FAIL lines printed in text, lowercased."""
    return {kind.lower() for kind in CHECK_TAG.findall(text)}


def all_check_lines(text: str) -> list[str]:
    """Every PASS/FAIL line printed in text (at most 80, each at most 200 characters), for the review of the checks."""
    return [line.strip()[:200] for line in text.splitlines() if CHECK_LINE.search(line)][:80]


def check_lines(text: str) -> tuple[int, list[str]]:
    """The PASS/FAIL lines printed in text: how many, and the failing ones (a header such as "PASS/FAIL" is neither)."""
    lines = [line.strip() for line in text.splitlines() if CHECK_LINE.search(line)]
    return len(lines), [line[:160] for line in lines if FAIL_WORD.search(line) and not PASS_WORD.search(line)]


def free_names(code: str) -> set[str] | None:
    """The names a code block reads but neither binds nor gets from builtins (None if it does not parse). An empty set
    means the block needs nothing from the session."""
    import ast as _ast
    import builtins

    try:
        tree = _ast.parse(code)
    except SyntaxError:
        return None
    loaded, bound = set(), set()
    for node in _ast.walk(tree):
        if isinstance(node, _ast.Name):
            (loaded if isinstance(node.ctx, _ast.Load) else bound).add(node.id)
        elif isinstance(node, (_ast.FunctionDef, _ast.AsyncFunctionDef, _ast.ClassDef)):
            bound.add(node.name)
        elif isinstance(node, _ast.arg):
            bound.add(node.arg)
        elif isinstance(node, _ast.alias):
            bound.add((node.asname or node.name).split(".")[0])  # "*" stays unbound: names from it count as free
        elif isinstance(node, _ast.ExceptHandler) and node.name:
            bound.add(node.name)
        elif isinstance(node, (_ast.Global, _ast.Nonlocal)):
            bound.update(node.names)
    return loaded - bound - set(dir(builtins))


WRITES_FILES = re.compile(r"""open\([^)]*['"][wax]b?\+?['"]|\.to_(?:csv|parquet|json|excel|pickle)\(|json\.dump\(|"""
                          r"""savefig\(|np\.save|\.write_text\(|\.write_bytes\(""")


def script_worthy(code: str, deliverables: tuple[str, ...] = ()) -> bool:
    """A long block that needs nothing from the session (no session variables, no run_file, load_skill or
    final_answer) and saves the solution: it runs better as a script, with real Python and a full traceback. Saving
    the solution means naming a deliverable file of the task, or, when the task names none, writing any file. Other
    blocks stay in the session, because later blocks may build on their variables (Super loaded its data, writing a
    debug file, in one such block, which ran as a script, and the next block failed five times on the variable it
    expected)."""
    lines = [line for line in code.splitlines() if line.strip() and not line.strip().startswith("#")]
    if len(lines) < AUTO_SCRIPT_LINES or free_names(code) != set():
        return False
    if "PASS" in code and "FAIL" in code:  # a check block: nothing builds on it, and checks can compute a lot (a
        return True                        # refit in the session's slow interpreter once ran for 1 h 44 min)
    if deliverables:
        return any(pathlib.PurePosixPath(name).name in code for name in deliverables)
    return bool(WRITES_FILES.search(code))


def bound_names(code: str) -> set[str]:
    """The names a code block assigns, defines or imports at any level."""
    import ast as _ast

    try:
        tree = _ast.parse(code)
    except SyntaxError:
        return set()
    names = set()
    for node in _ast.walk(tree):
        if isinstance(node, _ast.Name) and not isinstance(node.ctx, _ast.Load):
            names.add(node.id)
        elif isinstance(node, (_ast.FunctionDef, _ast.AsyncFunctionDef, _ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, _ast.alias):
            names.add((node.asname or node.name).split(".")[0])
    return names


WRITES_SCRIPT = re.compile(r"""open\(\s*['"]([\w./-]+\.py)['"]\s*,\s*['"][wa]|Path\(\s*['"]([\w./-]+\.py)['"]\s*\)"""
                           r"""\s*\.write_text""")


class ScriptingExecutor:
    """Wraps the session executor: a script-worthy block is saved as block_N.py and run with run_file; every other
    block, and every other attribute, goes to the session executor. The model's reply is left as it wrote it."""

    def __init__(self, inner, run_file, workdir: pathlib.Path, deliverables: tuple[str, ...] = (),
                 out: pathlib.Path | None = None, on_kept=None) -> None:
        self._inner, self._run_file, self._workdir = inner, run_file, workdir
        self.out, self.on_kept = out, on_kept  # the output folder, and who to tell when a block is kept by name
        self.deliverables = deliverables  # file names the task asks for
        self.blocks = 0
        self.defined_in: dict[str, str] = {}  # name -> the block file that set it (not in the session)

    def missing_name_note(self, error: str) -> str:
        """For a session error on an undefined name that an auto-run block set: say where it went."""
        match = re.search(r"variable `([^`]+)` is not defined|name '([^']+)' is not defined", error)
        name = match and (match.group(1) or match.group(2))
        if not name or name not in self.defined_in:
            return ""
        log(f"note: {name} was set in {self.defined_in[name]}, which ran as a script")
        return MISSING_NAME_NOTE.format(name=name, block=self.defined_in[name])

    def __getattr__(self, name):
        return getattr(self._inner, name)

    def __call__(self, code_action: str):
        if not script_worthy(code_action, self.deliverables):
            return self._inner(code_action)
        from smolagents.local_python_executor import CodeOutput, PrintContainer

        self.blocks += 1
        tmp = f"block_{self.blocks}.py"
        (self._workdir / tmp).write_text(code_action, encoding="utf-8")
        self._inner.state["_print_outputs"] = PrintContainer()  # no stale prints from the step before
        before = snapshot(self.out) if self.out is not None else {}
        try:
            text, failure = self._run_file(tmp), None
        except Exception as exc:
            text, failure = "", exc
        name = self.keep_as(code_action, tmp, before)
        self.defined_in.update({bound: name for bound in bound_names(code_action)})
        log(f"note: a long self-contained block ran as {tmp}" + (f", kept as {name}" if name != tmp else ""))
        head = AUTO_SCRIPT_NOTE.format(name=name)
        if failure is not None:  # the traceback is the message; session_error_note adds nothing to it
            raise RuntimeError(f"{head}{type(failure).__name__}: {failure}") from None
        return CodeOutput(output=None, logs=head + text, is_final_answer=False)

    def keep_as(self, code: str, tmp: str, before: dict) -> str:
        """Name the file after what the run did, not after guesses from the text: solve.py when it changed the
        outputs, verify.py when it printed PASS/FAIL checks and left the outputs alone, otherwise the block's own
        name. Phases is told, so a check run is recorded under verify.py."""
        if self.out is not None and snapshot(self.out) != before:
            final = "solve.py"
        elif "PASS" in code and "FAIL" in code:
            final = "verify.py"
        else:
            return tmp
        (self._workdir / final).write_text(code, encoding="utf-8")
        if self.on_kept is not None:
            self.on_kept(tmp, final)
        return final


def finish_gate_enabled() -> bool:
    """AGENT_FINISH_GATE=off lets final_answer through without PASS/FAIL checks (for tests and comparisons)."""
    return os.environ.get("AGENT_FINISH_GATE", "on").strip().lower() != "off"


VERIFY_WHY = {"none": "verify.py has not been run.", "crashed": "verify.py stopped with an error.",
              "no_lines": "verify.py printed no PASS/FAIL lines.",
              "changed": "the outputs changed after the last verify.py run.", "fail": "verify.py reported FAIL lines.",
              "missing": "verify.py has no [definition], [route] or [sanity] check yet.",
              "review": "the checks themselves have not been reviewed."}


def is_verify_script(name: str) -> bool:
    """A checking script: verify.py, or any name starting with verify (input checks such as check_inputs.py and
    solve scripts that print their own PASS lines do not count)."""
    return pathlib.Path(name).stem.lower().startswith("verify")


CUMSUM_DENSITY = re.compile(r"cumsum\(.*(?:pdf|kde|densit|\bdens\b|dens_|evaluate)|(?:pdf|kde|densit)\w*\.cumsum\(",
                            re.I)


def shortcut_notes(code: str, name: str) -> str:
    """Notes on two numerical shortcuts seen again and again in real runs, found in a script that was run: a CDF
    built as a cumulative sum of density values (three Super runs on a KDE quantile), and an integral cut at a finite
    bound where the task integrates to infinity (two runs on an expected shortfall). A note, never a block."""
    import ast as _ast

    notes = []
    lines = code.splitlines()

    def explained(number: int) -> bool:
        """A # comment that cites the task, on the flagged line or just above it, clears the note (an ordinary
        comment does not: Super's cumsum line had "# Compute CDF via cumulative trapezoidal integration" above it)."""
        here = lines[number - 1] if 0 < number <= len(lines) else ""
        above = lines[number - 2].strip() if 1 < number <= len(lines) + 1 else ""
        comments = [here.split("#", 1)[1] if "#" in here.split("'")[0].split('"')[0] else "",
                    above[1:] if above.startswith("#") else ""]
        return any(re.search(r"\btask\b", comment, re.I) for comment in comments)

    for number, line in enumerate(lines, 1):
        if CUMSUM_DENSITY.search(line) and not line.strip().startswith("#") and not explained(number):
            notes.append(CUMSUM_NOTE.format(name=name, number=number, line=line.strip()[:120]))
            break
    try:
        tree = _ast.parse(code)
    except SyntaxError:
        tree = None
    for node in _ast.walk(tree) if tree else []:
        func = getattr(getattr(node, "func", None), "attr", None) or getattr(getattr(node, "func", None), "id", "")
        if isinstance(node, _ast.Call) and func in ("where", "select", "choose"):
            draws = [inner for arg in node.args for inner in _ast.walk(arg)
                     if isinstance(inner, _ast.Call) and isinstance(inner.func, _ast.Attribute)
                     and inner.func.attr in RANDOM_DRAWS]
            if len(draws) >= 2 and not explained(node.lineno):
                notes.append(DRAWS_NOTE.format(name=name, number=node.lineno, line=_ast.unparse(node)[:140]))
                break
    for node in _ast.walk(tree) if tree else []:
        if not isinstance(node, _ast.Call):
            continue
        func = node.func.attr if isinstance(node.func, _ast.Attribute) else getattr(node.func, "id", "")
        if func != "quad" or len(node.args) < 3:
            continue
        bounds = [_ast.literal_eval(arg) for arg in node.args[1:3]
                  if isinstance(arg, (_ast.Constant, _ast.UnaryOp)) and _is_number(arg)]
        if any(abs(value) >= 5 for value in bounds) and not explained(node.lineno):
            notes.append(QUAD_NOTE.format(name=name, number=node.lineno,
                                          line=_ast.unparse(node)[:120]))
            break
    return "".join(notes)


def _is_number(node) -> bool:
    import ast as _ast

    try:
        return isinstance(_ast.literal_eval(node), (int, float))
    except ValueError:
        return False


def full_output(text: str) -> str:
    """The whole output of a run_file call, from the log its trailer names (the returned text keeps only the head and
    tail of a long output, which can hide a FAIL line)."""
    match = LOG_NAME.search(text)
    if match:
        try:
            return pathlib.Path(match.group(1)).read_text(encoding="utf-8", errors="replace")
        except OSError:
            pass
    return text


def snapshot(out: pathlib.Path) -> dict:
    """Every file in the output folder with its modification time and size."""
    files = {}
    for path in out.rglob("*"):
        try:
            if path.is_file() and not path.is_symlink():
                stat = path.stat()
                files[str(path.relative_to(out))] = (stat.st_mtime_ns, stat.st_size)
        except OSError:
            continue
    return files


def syntax_note(error: str, code: str | None) -> str:
    """After a block that Python could not parse: name the failing line and ask for that fix in the same format (a
    general "your format is wrong" hint after a plain bracket mismatch preceded Super's switch to JSON replies)."""
    match = re.search(r"Code parsing failed on line (\d+)", error)
    lines = (code or "").splitlines()
    if not match or not 0 < int(match.group(1)) <= len(lines):
        return PARSE_NOTE
    number = int(match.group(1))
    return SYNTAX_NOTE.format(number=number, line=lines[number - 1].strip()[:160])


FENCE_MARK = "```"
PY_FENCE = re.compile(r"```(?:python|py)[ \t]*\n")


def as_block(prefix: str, code: str) -> str:
    return f"{prefix.rstrip()}\n```python\n{code.strip()}\n```"


def parses(code: str) -> bool:
    import ast as _ast

    try:
        _ast.parse(code)
        return True
    except SyntaxError:
        return False


def converted_reply(content: str) -> tuple[str, str]:
    """Put a reply into the one form smolagents runs, Thought plus a ```python block, and say what was converted:
    "" (already right), "tags" (<code>...</code>), "fence" (a bare or python3 fence holding Python), or "json"
    ({"Thought": ..., "code": ...}: Super switched to JSON for 13 of 23 steps in one run, and none of them ran)."""
    if PY_FENCE.search(content):
        return content, ""
    match = re.search(r"<code>(.*?)(?:</code>|$)", content, re.S)
    if match and match.group(1).strip():
        return as_block(content[:match.start()], match.group(1)), "tags"
    match = re.search(r"```(?:python3)?[ \t]*\n(.*?)(?:\n```|$)", content, re.S)
    if match and match.group(1).strip() and parses(match.group(1)):
        return as_block(content[:match.start()], match.group(1)), "fence"
    match = re.search(r"\{.*\}", content, re.S)
    if not match:
        return content, ""
    try:
        obj = json.loads(match.group(0))
    except ValueError:
        return content, ""
    code = obj.get("code") if isinstance(obj, dict) else None
    if not isinstance(code, str) or not code.strip():
        return content, ""
    if "\n" not in code and "\\n" in code:  # escaped twice: one more level of escapes to undo
        code = code.replace("\\n", "\n").replace("\\t", "\t").replace('\\"', '"').replace("\\\\", "\\")
    thought = " ".join(str(obj.get("Thought") or obj.get("thought") or "").split())
    return as_block(f"Thought: {thought}", code), "json"


def normalize_reply(content: str) -> tuple[str, str]:
    """converted_reply, then bare_code_reply for a reply that holds Python but no block at all."""
    content, kind = converted_reply(content)
    if kind or PY_FENCE.search(content):
        return content, kind
    return bare_code_reply(content)


def bare_code_reply(content: str) -> tuple[str, str]:
    """A reply whose text, apart from its Thought: lines and stray fences, is itself Python with a call (Super once
    wrote final_answer("done") with no opening fence): return it as a python block."""
    lines = content.replace(FENCE_MARK, "").splitlines()
    thought = "\n".join(line for line in lines if line.strip().startswith("Thought:"))
    body = "\n".join(line for line in lines if not line.strip().startswith("Thought:")).strip()
    if body and not body.startswith("{") and "(" in body and parses(body):
        return as_block(thought or "Thought:", body), "bare"
    return content, ""


INVENTED_TURN = re.compile(r"\n\s*(?:Observation:|Calling tools:)")


def without_invented_turns(content: str) -> tuple[str, bool]:
    """Cut a reply at an "Observation:" or "Calling tools:" the model wrote itself (an invented result of its own
    code, and anything after it). This is what smolagents' stop sequences did, but applied to the visible reply only,
    so it never ends a reply inside the thinking."""
    opened = PY_FENCE.search(content)
    closed = content.find("\n```", opened.end()) if opened else -1
    start = closed + 4 if closed >= 0 else 0  # only after the first complete block: never inside the code itself
    match = INVENTED_TURN.search(content, start)
    if not match:
        return content, False
    return content[:match.start()].rstrip(), True


def no_block_placeholder(reply: str) -> str:
    """What stands in the history for a reply with no code block: its own Thought line (what the model meant to do)
    and one comment saying what the reply was, but not the reply itself, which the model would copy (Super repeated a
    typed-in JSON answer nine times while it stayed in the history)."""
    match = re.search(r"Thought:\s*(.+)", reply)
    thought = " ".join(match.group(1).split())[:300] if match else "(none given)"
    return NO_BLOCK_REPLY.format(thought=thought, what=NO_BLOCK_WHAT[no_block_kind(reply)], chars=len(reply))


def no_block_message(reply: str) -> str:
    """What was wrong with a reply that held no Python code block, said plainly (smolagents' own message speaks of a
    regex pattern)."""
    kind = no_block_kind(reply)
    why = NO_BLOCK_WHY[kind]
    if kind == "language":
        why = why.format(lang=re.search(r"```([A-Za-z][\w+-]*)", reply.strip()).group(1))
    return NO_BLOCK.format(why=why)


def no_block_kind(reply: str) -> str:
    """answer (results typed as JSON), json, tool, language or prose."""
    text = "\n".join(line for line in reply.strip().splitlines() if not line.strip().startswith("Thought:")).strip()
    language = re.search(r"```([A-Za-z][\w+-]*)", text)
    if text.startswith("{") or text.startswith("```json"):
        body = text.removeprefix("```json").removesuffix("```").strip()
        try:
            return "json" if {"code", "Thought", "thought"} & set(json.loads(body)) else "answer"
        except (ValueError, TypeError):
            return "json" if '"code"' in body else "answer"
    if "<tool_call>" in text or "<function=" in text:
        return "tool"
    if language and language.group(1).lower() not in ("python", "py"):
        return "language"
    return "prose"


def clean_messages(messages) -> list:
    """Drop smolagents' stock text that we replace with our own: the "Calling tools: [{'id': ..., 'function': ...}]"
    record it adds after every reply (it is merged into the model's own turn, a JSON-style tool call the model never
    wrote and then imitates; the reply above it holds the same code), the retry advice it adds after every error (it
    would follow our footer) and the empty "Last output from code snippet: None" line."""
    messages = [m for m in messages if str(getattr(getattr(m, "role", ""), "value", getattr(m, "role", "")))
                != "tool-call"]
    for message in messages:
        content = getattr(message, "content", None)
        for part in content if isinstance(content, list) else []:
            if isinstance(part, dict) and isinstance(part.get("text"), str):
                part["text"] = (part["text"].replace(SMOL_RETRY, "\n")
                                .replace("Last output from code snippet:\nNone", ""))
    return messages


def call_1_requirements(memory) -> list[str]:
    """The # comment lines of the first code block the model wrote (call 1 lists the requirements there)."""
    for step in getattr(memory, "steps", []):
        code = getattr(step, "code_action", None)
        if code:
            return requirement_comments(code)
    return []


def requirement_comments(code: str | None) -> list[str]:
    return [line.strip()[:200] for line in (code or "").splitlines() if line.strip().startswith("#")][:40]


class Phases:
    """Which phase the run is in, from what the harness sees: every run_file call (script, start time, result) and the
    output folder. UNDERSTAND is call 1; BUILD lasts until the deliverables check finds nothing wrong; VERIFY (checking
    and fixing) lasts until a verify script run after the last change to the outputs prints PASS/FAIL lines with no
    FAIL, which is FINISH. The VERIFY instructions, the task again and the call-1 requirements come once, uncut."""

    def __init__(self, out: pathlib.Path, instruction: str, library=None) -> None:
        self.out, self.instruction, self.library = out, instruction, library
        self.phase = "understand"
        self.verify_run: dict | None = None  # the latest verify script run: after, ok, count, fails, name, kinds
        self.kinds: set[str] = set()  # the [kind] tags of the latest watched run
        self.intro_sent = False
        self.pending = ""  # VERIFY instructions waiting to go out with the next observation
        self.review_sent = False  # the one review of the checks, sent when verify.py first passes
        self.lines: list[str] = []  # the check lines of the latest watched run
        self.writer: tuple[str, str] = ("", "")  # the latest script that changed the outputs, and its shortcut notes
        self.missing_notices = 0  # how many verify runs were told a required check kind is missing
        self.verify_runs = 0  # how many verify runs were recorded
        self.noticed_run = -1  # the verify run the last missing-kind notice counted
        self.review_unshown = False

    def wrap_run_file(self, run_file):
        def tracked(path: str, timeout: float | None = None) -> str:
            # A verify* script always counts. In VERIFY, any other script (an auto-run block_N.py, check_outputs.py)
            # counts too when it prints PASS/FAIL lines and leaves the outputs as they were (Super wrote its checks
            # in the session and reran them four times while the phase line kept asking for verify.py).
            named = is_verify_script(path)
            # solve.py never counts as the verify run, even when it prints PASS/FAIL lines: an FX run reached FINISH
            # on solve.py's own checks while its net delta was 35 times too large
            is_solve = pathlib.Path(path).stem.lower().startswith("solve")
            watch = named or (self.phase == "verify" and not is_solve)
            before = snapshot(self.out) if watch else {}
            try:
                notes = shortcut_notes(pathlib.Path(path).read_text(encoding="utf-8", errors="replace"),
                                       pathlib.Path(path).name)
            except OSError:
                notes = ""
            if notes:
                log(f"note: numerical shortcut in {pathlib.Path(path).name}")
            outputs_before = before if watch else snapshot(self.out)
            try:
                text = run_file(path) if timeout is None else run_file(path, timeout)
            except Exception as exc:
                self.note_writer(path, notes, outputs_before, named)
                if watch:  # FAIL lines printed before a non-zero exit still count
                    count, fails = check_lines(full_output(str(exc)))
                    self.kinds = check_kinds(full_output(str(exc)))
                    self.lines = all_check_lines(full_output(str(exc)))
                    if named or (fails and snapshot(self.out) == before):
                        self.record(path, before, count, fails, ok=bool(fails))
                if notes:
                    exc.args = (str(exc) + notes,)
                raise
            self.note_writer(path, notes, outputs_before, named)
            if watch:
                count, fails = check_lines(full_output(text))
                self.kinds = check_kinds(full_output(text))
                self.lines = all_check_lines(full_output(text))
                if named:
                    text = self.record(path, before, count, fails, ok=True) + text
                elif count and snapshot(self.out) == before:
                    self.record(path, before, count, fails, ok=True)
            return text + notes

        tracked.__doc__ = run_file.__doc__
        return tracked

    def rename(self, old: str, new: str) -> None:
        """A block that ran as old is kept as new (solve.py or verify.py): record it under its kept name."""
        if self.verify_run is not None and self.verify_run.get("name") == old:
            self.verify_run["name"] = new
        if self.writer[0] == old:
            self.writer = (new, self.writer[1])

    def note_writer(self, path: str, notes: str, outputs_before: dict, named: bool) -> None:
        """Remember the shortcut notes of the latest script that changed the outputs: if that script still holds a
        flagged shortcut, the outputs come from it (Super saw the cumsum note twice and kept the cumsum)."""
        if not named and snapshot(self.out) != outputs_before:
            self.writer = (pathlib.Path(path).name, notes)

    def record(self, path: str, before: dict, count: int, fails: list[str], ok: bool) -> str:
        """Store a verify run, against the output folder as it stands after the run; remove any file the run added to
        the output folder (verify.py only reads). Returns a note for the model if files were removed."""
        stray = [name for name in snapshot(self.out) if name not in before
                 and name not in ("reward.json", "pytest_report.json")]
        for name in stray:
            try:
                (self.out / name).unlink()
            except OSError:
                pass
        self.verify_runs += 1
        self.verify_run = {"after": snapshot(self.out), "ok": ok, "count": count, "fails": fails,
                           "name": pathlib.Path(path).name, "kinds": set(getattr(self, "kinds", set())),
                           "lines": list(getattr(self, "lines", []))}
        log(f"phase: {pathlib.Path(path).name} printed {count} PASS/FAIL lines, {len(fails)} FAIL"
            + (f"; removed {stray} from the output folder" if stray else ""))
        return STRAY_NOTE.format(names=", ".join(stray[:5])) if stray else ""

    def verify_state(self) -> str:
        """none, crashed, no_lines, changed, fail or pass (pass: the current outputs passed every check)."""
        run = self.verify_run
        if run is None:
            return "none"
        if not run["ok"]:
            return "crashed"
        if not run["count"]:
            return "no_lines"
        if snapshot(self.out) != run["after"]:
            return "changed"
        if run["fails"]:
            return "fail"
        if self.missing_kinds() and self.missing_notices < MISSING_NOTICES:
            return "missing"
        return "pass"  # after two notices a missing label no longer holds the run (Super once resent the same
        #                check block eight times, never adding the [sanity] line it was asked for)

    def missing_kinds(self) -> list[str]:
        kinds = (self.verify_run or {}).get("kinds", set())
        return [kind for kind in REQUIRED_KINDS if kind not in kinds]

    def intro(self, memory) -> str:
        """The VERIFY instructions with the task again and the model's own requirement list (sent once)."""
        self.intro_sent = True
        task_text = self.instruction if len(self.instruction) <= TASK_AGAIN_CHARS else (
            self.instruction[:TASK_AGAIN_CHARS] + "\n...[rest of the task: see the first message]")
        listed = call_1_requirements(memory)
        return (VERIFY_INTRO + f"\n\nTASK SPECIFICATION (again):\n{task_text}\n\nYOUR REQUIREMENTS FROM CALL 1:\n"
                + "\n".join(listed) + ("\n" + NO_REQS if len(listed) < 3 else "") + self.loaded_helpers())

    def loaded_helpers(self) -> str:
        """The function lists of the helper groups the model loaded, for the independent checks in verify.py."""
        library = self.library
        groups = [key.split(":", 1)[1] for key in getattr(library, "loaded", []) if key.startswith("helpers:")]
        if not groups or getattr(library, "helpers", None) is None:
            return ""
        return (HELPERS_FOR_VERIFY + "\n" + "\n".join(library.helpers.index(g) for g in groups))

    def enter_verify(self, memory) -> None:
        if self.phase != "verify":
            self.phase = "verify"
            log("phase: VERIFY")
        if not self.intro_sent:
            self.pending = self.intro(memory)

    def review_due(self, requests_left: int, late: bool) -> bool:
        """True when verify.py has just passed for the first time and there is budget to review the checks."""
        return (not self.review_sent and self.verify_state() == "pass" and requests_left >= REVIEW_MIN_LEFT
                and not late)

    def start_review(self, memory) -> None:
        """Queue the review of the checks (once): every check line of the last verify run and the requirements."""
        self.review_sent = True
        self.review_unshown = True  # the next phase line is the review line, even if the hold queued it
        run = self.verify_run or {}
        listed = call_1_requirements(memory)
        self.pending += REVIEW_NOTE.format(checks="\n".join(run.get("lines", [])) or "(none printed)",
                                           reqs="\n".join(listed) or "(none listed)")
        log("phase: review of the checks sent")

    def advance(self, memory, requests_left: int, late: bool = False) -> tuple[str, str]:
        """After a step: the phase line for the model, and any uncut text (the VERIFY instructions) to go with it."""
        if self.phase == "understand":
            self.phase = "build"
        if self.phase == "build" and not deliverable_problems(self.out, self.instruction):
            self.enter_verify(memory)
        review = self.phase == "verify" and self.review_due(requests_left, late)
        if review:
            self.start_review(memory)
        review = review or getattr(self, "review_unshown", False)
        self.review_unshown = False
        pending, self.pending = self.pending, ""
        if requests_left <= 3 or late:
            return PHASE_LAST, pending
        if self.phase == "build":
            return PHASE_BUILD, pending
        state = self.verify_state()
        run = self.verify_run or {}
        fails = "\n".join("  " + f for f in run.get("fails", [])[:8])
        missing = " or ".join(f"[{kind}]" for kind in self.missing_kinds())
        examples = "\n".join(f"  {KIND_EXAMPLES[kind]}" for kind in self.missing_kinds())
        if state == "missing" and not review and self.verify_runs != self.noticed_run:
            self.missing_notices += 1  # once per verify run, not per output: an edit between runs costs nothing
            self.noticed_run = self.verify_runs
            if self.missing_notices == MISSING_NOTICES:
                log(f"phase: {missing} still missing after {MISSING_NOTICES} notices; no longer required")
        kinds = [kind for kind in REQUIRED_KINDS if kind in run.get("kinds", set())]
        present = f", with {', '.join(f'[{kind}]' for kind in kinds)} lines" if kinds else ""
        line = PHASE_VERIFY["review" if review else state].format(lines=fails, count=run.get("count", 0),
                                                                   missing=missing, examples=examples,
                                                                   present=present)
        if run and not is_verify_script(run.get("name", "")):
            line += SAVE_HINT.format(name=run["name"])
        empty = empty_outputs(self.out)
        if empty:  # a check over an empty dict passes, so name what holds nothing
            line += EMPTY_NOTE.format(items="; ".join(empty))
        shape = structure_problems(self.out, self.instruction)
        if shape:  # the tests read the outputs in the shape the task's example shows
            line += STRUCTURE_NOTE.format(items="; ".join(shape))
        return line, pending


def session_error_note(error: str, code: str | None) -> str:
    """For an error in code run directly in the session: the code lines that mention a name or key quoted in the
    error message (at most 3, numbered; none when the message names nothing), then SESSION_HINT. Errors from run_file
    scripts already carry their traceback and get nothing."""
    if "ScriptFailed" in error or "Code execution failed" not in error:
        return ""
    located = located_session_error(error)
    if located:  # the interpreter recorded the failing statement itself
        return located + "\n" + SESSION_HINT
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


OUTPUT_PATH = re.compile(r"(?:/app/output|(?<![\w/])/output)/([A-Za-z0-9_.\-/]+\.[A-Za-z0-9]+)")


def deliverable_problems(out: pathlib.Path, instruction: str) -> list[str]:
    """What would make the saved outputs fail before any number is checked: an empty folder, a file the task names
    under /app/output or /output that is missing, a JSON/CSV/Parquet file that does not open, or a tree that breaks the
    platform's output rules (more than 256 files, more than 64 MiB, symbolic links)."""
    problems = []
    files = [p for p in out.rglob("*") if p.is_file() or p.is_symlink()]
    if not files:
        return [f"no file is saved in {out}"]
    for name in sorted(set(OUTPUT_PATH.findall(instruction))):
        if "<" in name or "*" in name:
            continue
        if not (out / name).exists():
            problems.append(f"{name} is named in the task but not saved in {out}")
    links = [p.name for p in files if p.is_symlink()]
    if links:
        problems.append(f"symbolic links are refused: {', '.join(links[:5])}")
    if len(files) > 256:
        problems.append(f"{len(files)} files saved; the limit is 256")
    total = sum(p.stat().st_size for p in files if p.is_file() and not p.is_symlink())
    if total > 64 * 2**20:
        problems.append(f"{total / 2**20:.0f} MiB saved; the limit is 64 MiB")
    for path in files:
        if path.is_symlink() or path.name in ("reward.json", "pytest_report.json"):
            continue
        try:
            if path.stat().st_size == 0:
                problems.append(f"{path.name} is empty")
            elif path.suffix == ".json":
                json.loads(path.read_text(encoding="utf-8"))
            elif path.suffix == ".csv":
                import pandas as pd
                pd.read_csv(path, nrows=5)
            elif path.suffix == ".parquet":
                import pyarrow.parquet as pq
                pq.read_metadata(path)
        except Exception as exc:
            problems.append(f"{path.name} does not open: {type(exc).__name__}: {str(exc)[:120]}")
    return problems


def json_templates(instruction: str) -> list:
    """The JSON examples of the task text (```json blocks), read leniently: <float>, <int>, ... stand for one value,
    "<NAME>" keys for any key, {...} and [...] for any content. Examples that still do not parse are skipped."""
    templates = []
    for block in re.findall(r"```json\s*\n(.*?)```", instruction, re.S):
        text = re.sub(r"//[^\n]*", "", block)
        text = re.sub(r"\{\s*\.\.\.\s*\}", "{}", text)
        text = re.sub(r"\[\s*\.\.\.\s*\]", "[]", text)
        text = re.sub(r",\s*\.\.\.(?=\s*[\]}])", "", text)
        text = re.sub(r"(?<![\"\w])<[^<>\"\n]{0,30}(?:list|array|vector|matrix|series)[^<>\"\n]{0,30}>(?![\"\w])", "[]",
                      text, flags=re.I)  # a list placeholder means any list, not one value
        text = re.sub(r"(?<![\"\w])<[^<>\"\n]{1,40}>(?![\"\w])", "null", text)
        text = re.sub(r"\.\.\.", "null", text)
        text = re.sub(r",(\s*[\]}])", r"\1", text)
        try:
            value = json.loads(text)
        except ValueError:
            continue
        if isinstance(value, dict) and value:
            templates.append(value)
    return templates


def _shape_problems(template, value, where: str, found: list) -> None:
    """Compare a saved value with the task's example: objects with their keys, lists, and single values."""
    if len(found) >= 10:
        return
    if isinstance(template, dict):
        if not template:
            return
        if not isinstance(value, dict):
            found.append(f"{where} should be an object (as in the task's example), not {type(value).__name__}")
            return
        wild = [key for key in template if re.fullmatch(r"<[^<>]+>", key)]
        for key, inner in template.items():
            if key in wild:
                continue
            if key not in value:
                found.append(f"{where}: key '{key}' from the task's example is missing")
            else:
                _shape_problems(inner, value[key], f"{where}.{key}", found)
        if wild:
            for key, inner in value.items():
                if key not in template:
                    _shape_problems(template[wild[0]], inner, f"{where}.{key}", found)
    elif isinstance(template, list):
        if not isinstance(value, list):
            found.append(f"{where} should be a list (as in the task's example), not {type(value).__name__}")
        elif template and value:
            _shape_problems(template[0], value[0], f"{where}[0]", found)
    elif isinstance(value, (dict, list)):
        found.append(f"{where} should be a single value (as in the task's example), not "
                     f"{'an object' if isinstance(value, dict) else 'a list'}")


def structure_problems(out: pathlib.Path, instruction: str) -> list[str]:
    """Saved JSON files whose structure differs from the task's own JSON example: an object where the example has one
    number, a missing key. An FX run saved cip_deviations_bps per pair and tenor where the task shows one number per
    pair, and the tests could not read it. Each file is matched with the example that shares most top-level keys."""
    templates = json_templates(instruction)
    found: list[str] = []
    for path in sorted(out.rglob("*.json")) if templates else []:
        if path.name in ("reward.json", "pytest_report.json") or path.is_symlink():
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue  # deliverable_problems reports files that do not open
        if not isinstance(data, dict):
            continue
        best = max(templates, key=lambda t: len(set(t) & set(data)))
        if len(set(best) & set(data)) * 2 < len([k for k in best if not re.fullmatch(r"<[^<>]+>", k)]):
            continue  # this file is not the one the example describes
        _shape_problems(best, data, path.name, found)
    return found[:10]


def empty_outputs(out: pathlib.Path) -> list[str]:
    """Saved outputs that hold nothing: a JSON key (top level, or one level down) whose value is {}, [], null or "",
    and a CSV file with a header but no rows. An FX run saved "cip_deviations_bps": {} and its checks, looping over
    that empty dict, all passed."""
    found = []
    for path in sorted(out.rglob("*")):
        if not path.is_file() or path.is_symlink() or path.name in ("reward.json", "pytest_report.json"):
            continue
        try:
            if path.suffix == ".json":
                data = json.loads(path.read_text(encoding="utf-8"))
                items = list(data.items()) if isinstance(data, dict) else []
                for key, value in items:
                    if value in ({}, None, ""):  # an empty list can be a legitimate answer (no violations)
                        found.append(f"{path.name}: key '{key}' is empty")
                    elif isinstance(value, dict):
                        found += [f"{path.name}: key '{key}.{sub}' is empty" for sub, inner in value.items()
                                  if inner in ({}, None, "")]
            elif path.suffix == ".csv":
                import pandas as pd
                if pd.read_csv(path, nrows=5).empty:
                    found.append(f"{path.name} has a header but no rows")
        except Exception:
            continue  # deliverable_problems reports files that do not open
    return found[:10]


def allow_version_attribute() -> None:
    """Let the session read x.__version__ (both models spent steps on a refused np.__version__). Every other dunder
    attribute stays refused: a version string grants nothing."""
    import smolagents.local_python_executor as executor

    original = executor.evaluate_attribute
    if getattr(original, "allows_version", False):
        return

    def evaluate_attribute(expression, state, static_tools, custom_tools, authorized_imports):
        if expression.attr == "__version__":
            value = executor.evaluate_ast(expression.value, state, static_tools, custom_tools, authorized_imports)
            return getattr(value, "__version__")
        return original(expression, state, static_tools, custom_tools, authorized_imports)

    evaluate_attribute.allows_version = True
    executor.evaluate_attribute = evaluate_attribute


SESSION_ERROR: dict = {"line": None, "src": None, "error": None, "exc": None}


def _same_failure(exc, recorded) -> bool:
    """True when exc is the recorded exception travelling outwards, or wraps it (raised while handling it). An
    unrelated new exception means the recorded one was caught by the code, so the record is replaced."""
    seen = 0
    while exc is not None and seen < 20:
        if exc is recorded:
            return True
        exc = exc.__cause__ or exc.__context__
        seen += 1
    return False


def track_session_error_lines() -> None:
    """Make a session error say which statement failed. smolagents reports only the top-level statement (for example
    the call of a function defined in the session); this records the innermost statement an exception passes through,
    with its line number and source, reset for every code block. break/continue/return/final_answer travel as
    exceptions inside the interpreter and are ignored."""
    import ast as _ast

    import smolagents.local_python_executor as executor

    if getattr(executor.evaluate_ast, "tracks_lines", False):
        return
    control = (executor.BreakException, executor.ContinueException, executor.ReturnException,
               executor.FinalAnswerException)
    original_ast, original_code = executor.evaluate_ast, executor.evaluate_python_code

    def evaluate_ast(expression, *args, **kwargs):
        try:
            return original_ast(expression, *args, **kwargs)
        except control:
            raise
        except Exception as exc:
            if isinstance(expression, _ast.stmt) and not _same_failure(exc, SESSION_ERROR.get("exc")):
                SESSION_ERROR.update(line=getattr(expression, "lineno", None),
                                     src=_ast.unparse(expression).split("\n")[0][:200],
                                     error=f"{type(exc).__name__}: {exc}"[:300], exc=exc)
            raise

    def evaluate_python_code(*args, **kwargs):
        SESSION_ERROR.update(line=None, src=None, error=None, exc=None)
        return original_code(*args, **kwargs)

    evaluate_ast.tracks_lines = True
    executor.evaluate_ast = evaluate_ast
    executor.evaluate_python_code = evaluate_python_code


def located_session_error(error: str) -> str:
    """The recorded failing statement, if it belongs to this error (an exception the code caught itself does not)."""
    recorded = SESSION_ERROR.get("error")
    if not recorded or SESSION_ERROR.get("src") is None:
        return ""
    message = recorded.split(": ", 1)[-1][:80]
    if message not in error and recorded[:80] not in error:
        return ""
    return f"\n[It failed at line {SESSION_ERROR['line']} of the code that defined it: {SESSION_ERROR['src']}]"


def run_seed() -> int | None:
    """The harness's QFBENCH_SEED as an integer, sent with every request (rule 4: pin the seed where the API
    supports it); None when it is unset or not a number."""
    try:
        return int(os.environ["QFBENCH_SEED"])
    except (KeyError, ValueError):
        return None


def start_watchdog(task_dir: pathlib.Path, out: pathlib.Path, seconds: float):
    """End the process at the hard time cap whatever is running. The cap in after_step is checked only between steps,
    and smolagents' per-step timeout cannot stop a thread inside numpy or scipy code: a check block in the session
    once ran for 1 h 44 min. The outputs already saved stay; the canary sweep runs first."""
    import threading

    def stop() -> None:
        log(f"hard time cap ({HARD_UNIT_SEC:.0f} s) reached inside a step: stopping the run")
        try:
            support.load_canary(task_dir)
            support.sweep_output(out)
        except Exception:
            pass
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)

    timer = threading.Timer(max(1.0, seconds), stop)
    timer.daemon = True
    timer.start()
    return timer


def resent_share(content: str, sent_lines: set) -> dict | None:
    """When a reply's code is mostly lines the model already sent (Super resent its whole session script in 9 of 15
    replies of one FX run, and lost 8 replies to the token limit): how much. Adds the reply's lines to sent_lines."""
    match = re.search(r"```(?:python|py)[ \t]*\n(.*?)(?:\n```|$)", content, re.S)
    lines = [line.strip() for line in (match.group(1) if match else "").splitlines()]
    lines = [line for line in lines if len(line) > 3 and not line.startswith("#")]
    seen = [line for line in lines if line in sent_lines]
    sent_lines.update(lines)
    if len(lines) < 30 or len(seen) < 0.8 * len(lines):
        return None
    written = WRITES_SCRIPT.search(match.group(1))
    return {"lines": len(seen), "share": len(seen) / len(lines), "chars": sum(len(line) for line in seen),
            "file": written and (written.group(1) or written.group(2)) or ""}


LOADERS = {"load_skill": "load_skill", "load_skills": "load_skill", "load_helpers": "load_helpers",
           "load_helper": "load_helpers"}


def rescue_loads(library, step) -> list[str]:
    """When a block failed, run the load calls it held that had not run yet (Super put its loads after reading files
    at a wrong path: the block stopped first, nothing was loaded, and it never loaded again). Returns what was loaded."""
    import ast as _ast

    try:
        tree = _ast.parse(getattr(step, "code_action", None) or "")
    except SyntaxError:
        return []
    done = []
    for node in _ast.walk(tree):
        if not (isinstance(node, _ast.Call) and isinstance(node.func, _ast.Name) and node.func.id in LOADERS
                and node.args and isinstance(node.args[0], _ast.Constant) and isinstance(node.args[0].value, str)):
            continue
        method, name = LOADERS[node.func.id], node.args[0].value
        key = f"{'skill' if method == 'load_skill' else 'helpers'}:{name}"
        if key in library.loaded:
            continue
        try:
            getattr(library, method)(name)
            done.append(key)
        except Exception:
            continue  # an unknown name: the model sees the loader's error when it calls it itself
    if done:
        log(f"note: block failed before its load calls; run for it: {', '.join(done)}")
    return done


def reply_usage(message) -> str:
    """One log line per reply: completion tokens, finish reason, and the size of the separate reasoning text when the
    server returns it (to see whether a reasoning budget is honoured: thinking should stay under budget + 500)."""
    try:
        choice = message.raw.choices[0]
        usage = getattr(message.raw, "usage", None)
        tokens = getattr(usage, "completion_tokens", None)
        details = getattr(usage, "completion_tokens_details", None)
        thinking_tokens = getattr(details, "reasoning_tokens", None) if details is not None else None
        reasoning = getattr(choice.message, "reasoning_content", None) or getattr(choice.message, "reasoning", None)
        return (f"usage: {tokens} completion tokens, finish {choice.finish_reason}, reasoning "
                f"{len(reasoning) if reasoning else 0} chars" + (f" ({thinking_tokens} tokens)" if thinking_tokens else "")
                + f", content {len(message.content or '')} chars")
    except Exception as exc:
        return f"usage: unavailable ({type(exc).__name__})"


def reasoning_settings() -> dict:
    """The reasoning switches sent with every request. AGENT_LOW_EFFORT=0 turns low effort off. AGENT_REASONING_BUDGET
    caps the thinking tokens (Nemotron 3 Super is trained for it; sent in the chat template and at the top level, as
    the first agent did); unset means REASONING_BUDGET, 0 sends none. In one FX run Super twice thought for all 4,000
    tokens and wrote nothing."""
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
        return self._add(f"skill:{name}", f"SKILL {name}", self.bodies[name] + self.helper_line(name))

    def helper_line(self, name: str, mark_loaded: bool = True) -> str:
        """The helper groups a skill names in its header, with their cards (Super loaded the fixed-income skill and
        then the data helpers, because nothing in that skill pointed to fixed_income)."""
        groups = [g for g in support.skill_helper_groups().get(name, [])
                  if self.helpers is not None and g in self.helpers.GROUPS]
        if not groups:
            return ""
        loaded = [g for g in groups if mark_loaded and f"helpers:{g}" in self.loaded]
        cards = "\n".join(f"- {g}: {self.helpers.GROUPS[g][0]}" + (" (already loaded)" if g in loaded else "")
                          for g in groups)
        return ("\n\nHELPER GROUPS FOR THIS SKILL (tested functions; load the ones the task needs with "
                "load_helpers(\"group\") in your next code block, and use them in solve.py or as checks in "
                f"verify.py):\n{cards}")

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
            fns["load_helper"] = self.load_helpers  # the singular is an easy slip; it should not cost a step
        if self.bodies:
            fns["load_skills"] = self.load_skill
        return fns

    def cards_block(self) -> str:
        """Level 1 for the prompt: the skill cards and the helper-group cards."""
        parts = []
        if self.bodies:
            parts.append("## Skill cards (method guidance; load_skill(\"name\") gives the full text)\n"
                         + "\n".join(f"- {name}: {desc}" for name, desc in self.cards))
        if self.helpers is not None:
            parts.append("## Helper group cards (tested functions; load_helpers(\"group\") lists a group's functions "
                         "with a usage line)\n" + self.helpers.cards())
        if not parts:
            return ""
        return "\n\n# Skills and helpers\n" + self.how_to_load() + "\n\n" + "\n\n".join(parts)

    def how_to_load(self) -> str:
        """The loading instructions for the prompt."""
        return HOW_TO_LOAD


def run(task_dir: pathlib.Path, out: pathlib.Path) -> int:
    missing = [k for k in ("MODEL_ENDPOINT", "MODEL_TOKEN", "MODEL_NAME") if not os.environ.get(k)]
    if missing:
        log(f"missing environment: {', '.join(missing)}; no model call made")
        return 0
    import importlib.resources

    import yaml
    from smolagents import CodeAgent, OpenAIModel

    allow_version_attribute()
    track_session_error_lines()

    import openai

    calls = {"n": 0, "seed": run_seed()}
    sent_lines: set[str] = set()  # every code line the model has sent, for spotting a resent script

    class CappedModel(OpenAIModel):
        def generate(self, messages, stop_sequences=None, **kwargs):  # every model request goes through here
            if calls["n"] >= MAX_REQUESTS:
                raise RuntimeError("request budget used")
            calls["n"] += 1
            log(f"request {calls['n']}")
            messages = clean_messages(messages)
            # No stop sequences. The House route answered "</code>" by leaving "</code" in the text; the markdown
            # closing tag "\n```" also matches the opening fence; and vLLM matches stop strings inside the thinking
            # too, where "Observation:" ends the reply early, empty (seen once on FX). An invented observation after
            # the code block is cut from the visible reply instead (without_invented_turns).
            stop = None
            if calls["seed"] is None:
                message = super().generate(messages, stop_sequences=stop, **kwargs)
            else:  # the harness's seed, for reproducible reruns where the route honours it
                try:
                    message = super().generate(messages, stop_sequences=stop, seed=calls["seed"], **kwargs)
                except openai.BadRequestError as exc:  # refused before admission: it used no request slot
                    log(f"the model route refused the request with a seed ({str(exc)[:120]}); continuing without it")
                    calls["seed"] = None
                    message = super().generate(messages, stop_sequences=stop, **kwargs)
            if isinstance(message.content, str):
                message.content = re.sub(r"</code(?!>)", "</code>", message.content)  # a cut-off closing tag
                message.content, invented = without_invented_turns(message.content)
                if invented:
                    log("note: text after an invented 'Observation:' or 'Calling tools:' was cut from the reply")
                message.content, converted = normalize_reply(message.content)
                if converted:  # the history then shows the right format, which the model copies
                    calls["json"] = converted == "json"
                    log(f"note: reply converted to a python block (was {converted})")
            if not (message.content or "").strip():  # e.g. a stop string matched inside the thinking
                log("note: empty reply")
            try:  # a reply stopped by the output-token limit: its code is incomplete; after_step says so
                calls["cut"] = message.raw.choices[0].finish_reason == "length"
            except Exception:
                calls["cut"] = False
            log(reply_usage(message))
            if calls["cut"]:  # never run half a script: replace the reply with a no-op (as pi does)
                calls["cut_chars"] = len(message.content or "")
                message.content = CUT_REPLY
            elif isinstance(message.content, str) and not PY_FENCE.search(message.content):
                # A reply with no code at all (Super once typed the results as JSON nine times, copying its own
                # earlier replies): keep it out of the history, as a cut reply is, and say what was wrong.
                calls["noblock"] = no_block_message(message.content)
                log(f"note: reply had no code block ({calls['noblock'][:60]}...)")
                message.content = no_block_placeholder(message.content)
            elif isinstance(message.content, str) and len(PY_FENCE.findall(message.content)) > 1:
                log(f"note: reply has {len(PY_FENCE.findall(message.content))} code blocks (run together)")
            if not calls["cut"] and isinstance(message.content, str):
                resent = resent_share(message.content, sent_lines)
                if resent:
                    calls["resent"] = resent
            return message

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
    start = time.monotonic()

    def after_step(step, agent=None) -> None:
        """Cut the observation (or error) the model will see next, add the steps left, and enforce the time cap."""
        left = max(0, MAX_REQUESTS - calls["n"])
        late = time.monotonic() - start > HARD_UNIT_SEC - LATE_SEC
        phase_line, verify_text = phases.advance(getattr(agent, "memory", None), left, late)
        seconds = max(0, int(HARD_UNIT_SEC - 60 - (time.monotonic() - start)))
        note = (f"\n{phase_line}\n[requests left: {left}; time left: about {seconds // 60} min {seconds % 60:02d} s] "
                "Reply: Thought (1 to 4 sentences), then one code block.")
        rescued = rescue_loads(library, step) if getattr(step, "error", None) is not None else []
        loaded = library.take()
        extra = f"\n\nLOADED (full text, not cut):\n{loaded}" if loaded else ""
        extra += verify_text  # the VERIFY instructions with the task again, uncut like loaded text
        # Reminders go after the notes about this output and before the phase line: the load reminder after each
        # output until something is loaded (at most LOAD_REMINDERS times; once was ignored), the requirements once.
        reminders = RESCUED_NOTE.format(names=", ".join(rescued)) if rescued else ""
        if (not library.loaded and calls.get("load_reminders", 0) < LOAD_REMINDERS
                and (library.bodies or library.helpers is not None)):
            calls["load_reminders"] = calls.get("load_reminders", 0) + 1
            limited = bool(LIBRARY_LIMIT.search(instruction))
            reminders += LOAD_REMINDER.format(limit=LIMIT_CLAUSE if limited else "")
            log(f"note: nothing loaded yet, reminder {calls['load_reminders']} added"
                + (" (task limits libraries)" if limited else ""))
        if getattr(step, "step_number", None) == 1 and len(requirement_comments(getattr(step, "code_action", None))) < 3:
            reminders += REQS_REMINDER
            log("note: fewer than 3 requirement comments in call 1, reminder added")
        note = reminders + note
        if calls.pop("json", False):
            note = FORMAT_NOTE + note
        resent = calls.pop("resent", None)
        if resent and not calls.get("cut"):
            advice = RESENT_REWROTE if resent["file"] else RESENT_OTHER
            note = RESENT_NOTE.format(saved=advice.format(file=resent["file"]), **resent) + note
            log(f"note: reply resent {resent['lines']} lines ({resent['share']:.0%})")
        if calls.pop("cut", False):
            note = CUT_NOTE.format(chars=calls.get("cut_chars", 0)) + note
            log("note: reply cut at the token limit (not run)")
        elif "Code parsing failed" in str(getattr(step, "error", "") or ""):
            note = syntax_note(str(step.error), getattr(step, "code_action", None)) + note
            log("note: code could not be parsed")
        elif "Error in code parsing" in str(getattr(step, "error", "") or ""):
            step.error.args = (no_block_message(str(getattr(step, "model_output", "") or "")),)
            log("note: reply had no code block")
        if calls.get("noblock"):  # the reply was replaced by a no-op in the history; say what was wrong
            note = f"\n[Warning: {calls.pop('noblock')}]" + note
        seen = f"{getattr(step, 'error', '') or ''}{getattr(step, 'observations', '') or ''}{note}"
        if "[Warning:" in seen:  # side notes alone were mostly ignored: the phase line points back to them
            note = note.replace(f"\n{phase_line}\n", f"\n{WARNING_FIRST}{phase_line}\n", 1)
            log("note: warning(s) in this output")
        if getattr(step, "error", None) is not None:
            hint = session_error_note(str(step.error), getattr(step, "code_action", None))
            if agent is not None and isinstance(agent.python_executor, ScriptingExecutor):
                hint += agent.python_executor.missing_name_note(str(step.error))
            if "It failed at line" in hint:
                log(f"note: session error located at line {SESSION_ERROR['line']}: {SESSION_ERROR['src']}")
            elif hint:
                log("note: session error, no location recorded")
            step.error.args = (cap_text(str(step.error)) + hint + extra + note,)  # str(error) goes into the next prompt
        elif getattr(step, "observations", None) is not None:
            step.observations = cap_text(step.observations) + extra + note
        else:  # nothing printed
            step.observations = extra.strip() + note
        if agent is not None and time.monotonic() - start > HARD_UNIT_SEC - 60:
            log("time cap reached: interrupting")
            agent.interrupt()

    checked = {"done": False}

    def deliverables_checked(final_answer, memory, agent=None) -> bool:
        """Refuse the first final_answer once if the saved outputs would fail before any number is checked (not with
        3 or fewer requests left, when the phase line itself says to finish, and within the shared cap on holds)."""
        if (checked["done"] or time.monotonic() - start > HARD_UNIT_SEC - LATE_SEC
                or MAX_REQUESTS - calls["n"] < FINISH_GATE_LEFT or calls.get("holds_total", 0) >= MAX_HOLDS):
            return True
        checked["done"] = True
        problems = deliverable_problems(out, instruction) + empty_outputs(out) + structure_problems(out, instruction)
        if problems:
            calls["holds_total"] = calls.get("holds_total", 0) + 1
            log(f"final_answer held back: {problems}")
            raise ValueError("Not finished: " + "; ".join(problems) + ". Fix these and save again, then call "
                             "final_answer('done').")
        return True

    holds: set[str] = set()

    def verified_before_finishing(final_answer, memory, agent=None) -> bool:
        """The finish gate (after the DeepSeek harness's turn-stopping hooks), a backstop for the VERIFY phase: while
        enough requests remain, hold final_answer if verify.py has not passed every check on the current outputs, at
        most once per reason and twice in all. The first hold brings the VERIFY instructions if they were not sent."""
        left = MAX_REQUESTS - calls["n"]
        state = phases.verify_state()
        late = time.monotonic() - start > HARD_UNIT_SEC - LATE_SEC
        if calls.get("holds_total", 0) >= MAX_HOLDS:  # all holds share one cap: they must not eat the last requests
            return True
        if finish_gate_enabled() and phases.review_due(left, late):
            calls["holds_total"] = calls.get("holds_total", 0) + 1
            phases.start_review(memory)
            log(f"final_answer held back: review of the checks ({left} requests left)")
            raise ValueError(VERIFY_HOLD.format(why=VERIFY_WHY["review"]))
        writer, shortcut = phases.writer
        if (finish_gate_enabled() and shortcut and "shortcut" not in holds and left >= FINISH_GATE_LEFT
                and not late):
            holds.add("shortcut")
            calls["holds_total"] = calls.get("holds_total", 0) + 1
            log(f"final_answer held back: {writer} still holds a flagged numerical shortcut")
            raise ValueError(SHORTCUT_HOLD.format(name=writer) + shortcut)
        if (not finish_gate_enabled() or left < FINISH_GATE_LEFT or state == "pass" or state in holds
                or len(holds) >= 2 or time.monotonic() - start > HARD_UNIT_SEC - LATE_SEC):
            return True
        if phases.verify_run is None and deliverable_problems(out, instruction):
            return True  # nothing to verify yet: deliverables_checked already named what is missing
        holds.add(state)
        calls["holds_total"] = calls.get("holds_total", 0) + 1
        phases.enter_verify(memory)
        log(f"final_answer held back: {state} ({left} requests left)")
        raise ValueError(VERIFY_HOLD.format(why=VERIFY_WHY[state]))

    templates = yaml.safe_load(importlib.resources.files("smolagents.prompts").joinpath("code_agent.yaml").read_text(encoding="utf-8"))
    inputs = support.input_files(task_dir)  # the call-1 example reads a real input file, not a guessed path
    example = next((f for f in inputs if f.suffix.lower() == ".csv"), None)
    templates["system_prompt"] = SYSTEM_PROMPT.replace(
        'df = pd.read_csv("<an input file from the task message>")',
        f'df = pd.read_csv("{example.as_posix()}")' if example else
        'df = pd.read_csv("<an input file, by its path in the task message>")')
    tools = make_tools(task_dir, workdir, RUN_TIMEOUT_SEC, (str(AGENT_DIR),))
    phases = Phases(out, instruction, library)
    tools["run_file"] = phases.wrap_run_file(tools["run_file"])  # every script run is seen, by name and result
    agent = CodeAgent(
        tools=[],
        model=model,
        prompt_templates=templates,
        max_steps=MAX_STEPS,
        planning_interval=None,
        code_block_tags="markdown",
        additional_authorized_imports=["*"],
        executor_kwargs={"timeout_seconds": STEP_TIMEOUT_SEC,
                         "additional_functions": {**tools, **library.functions()}},
        instructions=(INSTRUCTIONS + support.environment_note() + library.cards_block()
                      + (f"\n\n# Rules that always apply\n{notes}" if notes else "")),
        step_callbacks=[after_step],
        final_answer_checks=[deliverables_checked, verified_before_finishing],
        verbosity_level=1,
        max_print_outputs_length=200_000,  # cap_text alone cuts what the model sees (keeping the tail)
    )
    named = tuple(sorted({n for n in OUTPUT_PATH.findall(instruction) if "<" not in n and "*" not in n}))
    agent.python_executor = ScriptingExecutor(agent.python_executor, tools["run_file"], workdir, named, out,
                                              phases.rename)
    watchdog = start_watchdog(task_dir, out, HARD_UNIT_SEC - (time.monotonic() - start))
    try:
        agent.run(task)
    finally:
        watchdog.cancel()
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
