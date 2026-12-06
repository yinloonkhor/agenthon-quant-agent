"""Track 1 agent, version 7_11a: request-budget fixes from the forensics of the units that never saved their files.
Text mode runs the script so far after each cut part that parses (files are saved as their sections arrive; a
failure ends text mode so it can be fixed), and ends after TEXT_CHAIN_MAX cut parts in a row; read_file widens a part
of a .py script to whole top-level statements (tools.widen_window) and counts a negative offset from the end.

Track 1 agent, version 4_16: version 4_15 (below) with fixes from the analysis of its runs on new units: JSON
example placeholders like <object> mean any object (the output check had asked for a single value); a faster
helpers.risk.gpd_fit (scipy's fit refined once) and guidance to use scipy inside rolling loops; a diagnosis when a
script is killed by the system (likely out of memory); the runner keeps variables up to 32 MB; year_fraction says to
use intraday=True with timestamps; per-group work vectorized.

Track 1 agent, version 4_15: version 4_14 (below) with requests refused for a transient reason (429, 5xx, a
dropped connection) retried after a wait instead of ending the unit (RETRY_WAITS, at most RETRY_TOTAL_SEC per run).

Track 1 agent, version 4_14 (from 4_13: the trace-analysis fixes; and 4_12: the coverage additions): scripts run
through t1_runner.py, which keeps a script's variables after each successful run, so after an append only the new
lines run (a slow early stage is not paid again; a full run is used whenever the new lines cannot run on their own);
near the end, with named files missing, a [Rescue] note lists the kept variables so a short save section can write
them.

Track 1 agent, version 4_9: version 4_8 (below) with an edit that matches apart from indentation shifted to the
file's indentation, the place a timed-out script was stopped (faulthandler dump) and its last printed lines, and
helper fixes (which rate is base and which is quote in fx_forward, a bill shorter than one coupon period in
bootstrap_par_curve_gaps, return values on the helper cards). Also: a reply without a tool call adds no user message
(the chat template drops all earlier reasoning before the last user message); its note replaces the closing reminder
of the last message, as in 4_2. Reasoning goes back as both reasoning_content and reasoning. After repeated cuts the
note says to continue the same script, not to start a new version.

Track 1 agent, version 4_8: version 4_7 (4_6 plus the model's reasoning sent back with each assistant turn) with
the tool names and argument keys the model was trained on, translated at the boundary (see OUTWARD_NAMES).

Track 1 agent, version 4_6: version 4_5 (below) with two fixes from its two train runs: a script run is cut
short so it ends RUN_RESERVE_SEC before the watchdog (a rerun took the Black-Scholes example past 585 s), and the
helpers read "ACT/365" as days / 365 (they refused it as ambiguous three times; every task that writes it means that).

Track 1 agent, version 4_5: version 4_4 (below) with every overwrite allowed again, as in 4_3 (4_4's rule, an
overwrite only after a failed run, refused SMA's rewrite of a script that ran but saved nothing 4 times, and on the
Black-Scholes example the churn moved into 15 new scratch scripts), and a helper for par curves with gaps
(fixed_income.bootstrap_par_curve_gaps: zero-coupon and yield curve called bootstrap_par_curve with maturities
1, 2, 3, 5, 7, 10, which it refuses, and wrote their own bootstrap).

Track 1 agent, version 4_4, built from version 4_3 (below), from its 12-unit train run. New in 4_4:
- (Undone in 4_5) An existing script is overwritten only when its last run failed.
- A .py script is run after every write_file, append_file and edit_file unless the call says run=false (02 ran
  every code block; in 4_3, 88 of 91 writes and edits left run out, and 52 of 229 requests were separate run_file
  calls; on FX forward six unrun sections ended in an indentation error at line 471 found only at the end).
- After CUT_STREAK replies in a row were cut at the output limit with their call lost, write_file is not offered
  until a call goes through, and a note says to send the script in parts with append_file (on yield curve 4_3 lost 7
  replies in a row to whole-script rewrites of about 12,000 characters; a cut reply never reaches the harness, so a
  refusal cannot act on it, but the model follows the tool list it is given).

Version 4_3's description follows.

Track 1 agent, version 4_3, built from version 4_1 (below). New in 4_3, from the research round (BATS, "More with
Less" turn control, SWE-agent's interface design, NVIDIA's model card):
- Budget notes: the steps line gives requests and seconds left, and one [Budget] note each at 12, 6, 3 and 1 requests
  left, from "save every output now" to "last request". Removing such reminders cost 5-17 points in "More with Less".
- A finish phase: in the last FINISH_LEFT requests only write_file, append_file, edit_file, run_file and final_answer
  are offered (7 of 8 train failures of 04 used all 24 requests; final_answer came in 3-5 of 12 runs).
- Reasoning budget 800 instead of 1,500 (the route closes thinking by budget+500 tokens, which come out of the 4,000).
- From the 02-vs-04 train comparison: the CSV output check flags only a column with no value in any row (tasks
  require NaN in some rows, and 04 chased them for about 20 requests on three passing units); a note says to call
  final_answer once every named file is saved and checked; the write cap is 8,000 characters and an existing script
  may be overwritten (02 passed with whole programs of 6-10k characters; 04 lost 8 of 24 requests to refusals on
  yield curve); the prompt says to save each output as soon as it is computed. Output names in subheadings of an
  output section now count (4 of 12 train tasks name their files only there, so neither the missing-file notes nor
  the final note could speak), and JSON examples with masked digits (0.0XXXXXX) are read, so zero-coupon's "1" keys
  are compared with saved "1.0" keys.
- write_file and append_file results give the script's outline (functions with line numbers); a read_file of a script
  whose every line the model sent itself is answered once with that fact and the outline instead of the text (28 of
  40 reads in 12 train runs of 4_1).
- Each reply's token use and seconds are logged ("[smol] usage: ..."), with totals at the end (from 4_2).

Version 4_1's description follows.

Track 1 agent, version 4_1, built from version 04 (3_11, below). New in 4_1:
- search_file(path, text, context=2): the numbered lines that contain a text, so the model finds code instead of
  paging through its script with read_file (16% of all requests in 12 train runs).
- The notes on unsaved named files list them in the task's order and say which to save first.
- The output check compares a saved JSON file with the task's JSON example for it (key names and types, never
  values): a train run saved keys "1.0" where the example had "1".
- Each request shortens the tool results older than KEEP_FULL_STEPS steps (SWE-agent: 18.0% vs 15.0% with the full
  history; our late requests got slow and one run hit the watchdog at 585 s). The stored history stays complete.
- The overwrite refusal and the lost-call note state the script's line count and last line.

Version 04's description follows (it is version 3_8 plus write sizes, tolerant arguments and the watchdog).

Track 1 agent, version 3_8 ("hybrid"): version 3_7 (native tool calling, below) plus, from version 3_6, the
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
import random
import re
import sys
import threading
import time

os.environ.setdefault("HOME", "/tmp")  # the platform runs as uid 65534 with no home and a read-only root
os.environ.setdefault("HF_HOME", "/tmp/hf")
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import support  # noqa: E402
import tools as toolbox  # noqa: E402

MAX_REQUESTS = 25  # 6_8: the Final admits 25 requests per unit (Development: 24); see send() for lost requests
HARD_UNIT_SEC = float(os.environ.get("AGENT_HARD_CAP_SEC", "600"))
CARD_CAP_SEC = 1200  # 6_8: the Final unit limit is the card's timeout_sec (600-2400 s); we use at most this much,
# since the 24 hours of a run are shared by all its units (a unit that hit 585 s at 600 gets room; most end early)
PROCESS_START = time.monotonic()  # the platform's clock starts with the process
OBSERVATION_CHARS = 1500  # tool results sent back are cut to this, keeping the tail of a traceback
LOAD_BUDGET_CHARS = 65000  # 7_25: +1k helper pointers; 7_23: +3.9k; 7_22: +3.9k; 7_21: +3.9k speed and exact-code notes; 7_20: +2.9k; 7_19: +4k code lines; 7_18: +2.8k notes; 7_16: was 38000 in 7_13 (the coin-flip and flaky-unit notes added up to 7.4k to the skills a unit loads); total level-2 text (skills and helper groups) the model may load in one run (5_11: was 30000;
# the notes and helpers grown since v05 left 36 units without a picked helper group, 3 at 38000)
MAX_OUTPUT_TOKENS = 4000  # per request, thinking included (competition limit)
REASONING_BUDGET = 800  # thinking tokens per reply, sent with every request (AGENT_REASONING_BUDGET overrides)
# 7_11: a deep-reasoning turn (low effort off, this thinking cap) where thinking pays most: the request after the
# same script error came back and the request after final_answer was held (7_13: no longer the first request). r74/r75
# replies used 149 thinking tokens on average (cap 800, low effort); a cut reply is now kept by text mode.
DEEP_REASONING_BUDGET = 1600  # 7_12: was 2400 (r76: 4 of 25 plan turns and 2 of 10 same-error turns cut)
LOAD_REMINDERS = 3  # the load reminder repeats after each output until something is loaded, at most this often
RUN_TIMEOUT_SEC = 120  # per script run (run_file)
RUN_RESERVE_SEC = 20  # 4_6: a script run stops this long before the watchdog, so the run ends normally
STEP_TIMEOUT_SEC = RUN_TIMEOUT_SEC + 30  # per python (notebook) call, as 3_6's step timeout, so run_file stops first
SILENT_REPLIES = 2  # this many replies in a row without a tool call end the run
RETRY_WAITS = (10, 30, 60, 60, 90)  # 4_15: seconds before each retry of a refused request (5_1: longer, two v05 runs
# still ended on 429s after 5/15/30)
RETRY_TOTAL_SEC = 300  # most waiting for retries in one run (5_3: was 150; 17 of 51 learning runs still stopped on
# 429s with 150 s, while the 600 s cap left time to wait; RETRY_RESERVE_SEC still keeps time to save)
RETRY_JITTER = 0.2  # 5_1: each wait is stretched by up to this share, so parallel runs do not retry in step
RETRY_RESERVE_SEC = 120  # no retry wait once fewer seconds than this remain before the hard cap
MAX_SALVAGES = 2  # a cut write_file/append_file is salvaged at most this often in a row for the same file

SYSTEM_PROMPT = """You are an expert quantitative-finance programmer. You solve the task by writing Python scripts and running them, using the tools you are given.
Act only through tool calls. One reply may hold several tool calls; they run in order.
Scripts run in full Python with the work directory as the current directory; each script reads its inputs and saves
what a later script needs. Files you write persist. If a script fails, you get its traceback with the failing line.
Roles: python(code) is a notebook for looking at the inputs and small calculations; its variables persist between
calls. The solution goes in script files, written with write_file (a longer one in sections, then append_file),
fixed with edit_file; every write, append or edit of a .py script runs it and returns its output in the same
result. Each call writes at most 8,000 characters (about 200 lines).
Each tool result ends with a <system-reminder> from the harness: the steps left and any note about your last reply.
Follow it in your next reply.

How to spend your calls:
- Call 1: inspect the inputs in the notebook, python(code): print what the previews in the task do not show (shapes,
  columns, dtypes, ranges). In the same reply, load the skills and helper groups whose cards fit the task
  (load_skill, load_helpers).
- Call 2: write the full solution as solve.py, with asserts on the key invariants, saving every deliverable, and run
  it: write_file("solve.py", code, run=true).
- Each reply is cut at 4,000 tokens, thinking included. If solve.py is longer than about 200 lines, write it in
  sections: write_file("solve.py", part_1, run=true) now, append_file("solve.py", part_2, run=true) next.
- Save each output file as soon as it is computed, so an error later in the script does not lose it.
- Later calls: fix only what failed, with edit_file("solve.py", old_text, new_text, run=true); it shows the edited
  lines and the new output. If the same error appears twice, change approach.
- Print only key numbers and shapes, never whole tables.
- When the deliverables are saved and your asserts pass, call final_answer("done").
- In the last 3 steps only write_file, append_file, edit_file, run_file and final_answer are offered: save
  whatever outputs you have, then call final_answer("done").

{instructions}"""

INSTRUCTIONS = """Task rules:
- Paths in the task text may be written for another layout (for example /app/data/...): use the real paths given in
  the task message. Save deliverables only in the output directory named there.
- Implement exactly the methods, formulas, conventions, file names, columns, formats and units the task states.
  Compute everything from the inputs; never hardcode results or write placeholder values.
- Read columns with df["name"], never df.name (row.T is the transpose, not the column T).
- No network. Libraries: numpy, pandas, scipy, pyarrow, statsmodels, scikit-learn, arch."""

CUT_NOTE = (f"\nYour last reply was cut at the {MAX_OUTPUT_TOKENS:,}-token output limit and its tool call was lost: "
            "nothing was written or run. Send the same content in parts of at most about 80 lines, without comment blocks: "
            "write_file with "
            "the first part, then append_file with the next, each with run=true.")
# 4_1: when a script is being built, the note says what it holds (5 of 24 overwrite refusals came right after a cut:
# the model resent the whole script with write_file). 4_3: overwrites are allowed, so the lost call may have been a
# rewrite; the note names both cases.
CUT_SCRIPT_NOTE = (f"\nYour last reply was cut at the {MAX_OUTPUT_TOKENS:,}-token output limit and its tool call was "
                   "lost. Nothing was written: {name} is unchanged, {lines} lines ending with: {last}. If you were "
                   "adding a section, continue with append_file from there; if you were rewriting it, send the new "
                   "version as write_file with its first part, then append_file. At most about 80 lines per call, without "
                   "comment blocks (6_9: a cut tends to repeat when the next call is as long).")
NOT_RUN_NOTE = ("\n(Not run yet. Run each section as you add it, with run=true, so an error shows while it is small; "
                "every section left unrun is checked only at the end.)")
# 4_1: the files in the task's order and the one to save first (a list alone did not say where to start)
NOTHING_SAVED = ("\nYour script ran, but none of the {n} files named in the task is saved yet ({names}). Save {first} "
                 "first, in the section that computes it, then the others as you go.")
LATE_MISSING = ("\nFew requests are left and {k} of {n} files named in the task are still not saved: {names}. Save "
                "{first} first, in the section that computes it, then the others; save what you have now.")
KEEP_FULL_STEPS = 5  # tool results of the last this many steps go to the model in full; older ones are shortened
OLD_HEAD_CHARS, OLD_TAIL_CHARS = 300, 200  # what an older tool result keeps of its start and end
SHORTENED = "\n...[older output shortened: {n} characters]...\n"
LOADED_MARK = "\n\nLOADED (full text, not cut):\n"
# 5_5: steps in a row that only read (notebook, read_file, grep, loads) before the note below; a run of swap-curve read a
# 400-line template in pieces for 18 requests and never wrote a script
READ_TOOLS = ("python", "read_file", "search_file", "load_skill", "load_helpers")
READ_STREAK = 5
READ_NOTE = ("\n[Reading] {n} steps in a row only read files or inputs, and {k} named output file(s) are not saved yet. "
             "Write your script now with what you know (when the task gives a template or starter script, copy it as "
             "your script, run it, then change what the task says), and look things up only when a run needs them.")
LATE_LEFT = 9  # requests left at which missing named files are pointed out once (5_1: was 6, too late to act)
# 4_14: near the end, with named files still missing, the note lists the variables the script's last successful run
# kept, so a short appended save section can write them without rerunning anything (stable-residual held its monthly
# results in a list and timed out before its final "write outputs" section, in all three runs)
RESCUE_LEFT = 5  # 5_1: was 3; at 3 the model had no room left to act on it
RESCUE_VARS = 15  # most variables named in the note
RESCUE = ("\n[Rescue] {k} named file(s) are still missing ({names}). The variables from the last successful run of "
          "{script} are kept: {vars}. append_file runs only the new lines, with these variables: append a short "
          "section that saves the missing files from them now (to_csv / json.dump), without recomputing anything.")
# 4_3: one note each when this many requests are left (BATS, "More with Less": numbers, after every result)
BUDGET_NOTES = {
    12: "\n[Budget] Half of your requests are used. Every file named in the task should be saved by now, computed "
        "by your script even if some values still need fixing (never placeholders); fix the values after that.",
    6: "\n[Budget] 6 requests left: stop exploring (no more reading or notebook checks). Fix what fails with "
       "edit_file(..., run=true) and keep every output saved.",
    3: "\n[Budget] 3 requests left: from now on only write_file, append_file, edit_file, run_file and final_answer are "
       "offered. Make sure every output is saved, then call final_answer.",
    1: "\n[Budget] This is your last request: what is saved after it is scored, and nothing more runs. If one edit "
       "fixes an output, make it with run=true; otherwise call final_answer.",
}
# 6_9: text mode after a cut. A reply cut at the 4,000-token limit inside a tool call comes back with no call and no
# content (336 of 366 cut replies in r65-r68), so the write is lost. A plain-text reply cut at the limit keeps its
# text (probe: 15,242 characters of code arrived with finish_reason "length"). After a cut, the next request asks for
# the code as plain text in one ```python block, with tool_choice "none" and thinking off (as the NeMo Gym agent's
# recovery turn and another Track 1 team's text-mode agent do); the harness appends it to the script and runs it. A
# block cut again keeps its complete leading lines and asks for the rest. A closed block or a tool call ends text mode.
TEXT_MODE_NOTE = ("\nYour last reply was cut at the 4,000-token limit and its tool call was lost: nothing was written. "
                  "Reply now WITHOUT a tool call: send the next part of {name} as plain text in ONE ```python block "
                  "(at most about 150 lines). The harness {how} and runs it once the block is closed. {where}")
TEXT_CONTINUE_NOTE = ("\nThat reply was cut at the output limit: its {n} complete lines were added to {name} (now "
                      "{total} lines; {where}; {ran}), ending with:\n{last}\nSend the rest the same way, as plain "
                      "text in ONE ```python block that starts by repeating those last lines exactly, then continues "
                      "(no tool call; the harness joins the parts on the repeated lines). When the script is "
                      "complete, close the block with ``` and the harness runs it.")
# 7_16: overlap join: r79 etf-lead-lag resumed a few lines after the cut (a dict lost its first entries) and other
# runs resumed mid-line ("unterminated string literal" loops); the continuation now repeats the last lines and the
# harness drops the repeat
OVERLAP_MAX = 30


def tail_lines(text: str, n: int = 2) -> str:
    """7_16: the last n non-blank lines (for the continuation note)."""
    return "\n".join([ln for ln in text.splitlines() if ln.strip()][-n:])[-300:]


def drop_overlap(code: str, before: str) -> tuple[str, int]:
    """7_16: a continuation that repeats the script's last lines: those k leading lines are dropped. The longest run
    of up to OVERLAP_MAX lines that equals the end of the script (trailing spaces and blank lines ignored at the
    script's end) counts, if one of its lines has 8+ characters (a lone ')' or 'else:' is no evidence)."""
    old = [ln.rstrip() for ln in before.splitlines()]
    while old and not old[-1].strip():
        old.pop()
    new = code.splitlines(keepends=True)
    lead = 0
    while lead < len(new) and not new[lead].strip():
        lead += 1  # blank lines before the repeat
    for k in range(min(OVERLAP_MAX, len(new) - lead, len(old)), 0, -1):
        part = [ln.rstrip() for ln in new[lead:lead + k]]
        if part == old[-k:] and any(len(ln.strip()) >= 8 for ln in part):
            return "".join(new[lead + k:]), k
    return code, 0
TEXT_DONE_NOTE = "\nThe code block was added to {name}{ran}. Tools are available again."
SIZE_WARN_TOKENS = 3000  # 6_9: a write reply at or above this many output tokens gets SIZE_NOTE
SIZE_NOTE = ("\n[Size] That reply used {used:,} of the {limit:,} output tokens; a longer one is cut and its call lost. "
             "Keep the next write or append to about half that size.")
CUT_STREAK = 2  # 4_4: replies in a row cut with their call lost, after which write_file is not offered
CUT_NO_WRITE = ("\n[Size] Your last {n} replies were cut at the 4,000-token limit, each trying to send more than fits in "
                "one reply, so write_file is not offered until a call goes through. Continue in the same file: "
                "append_file adds the next part (at most about 80 lines, no comment blocks) and edit_file changes part of it; keep "
                "{stem}.py as the one script, with no new versions.")
FINISH_LEFT = 3  # requests at the end that offer only FINISH_TOOLS
WRITE_ONLY_LEFT = 6  # 6_4: with named files missing, only FINISH_TOOLS from this many requests left
FINISH_TOOLS = ("write_file", "append_file", "edit_file", "run_file", "final_answer")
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
OUTPUT_OK = ("\nOutput check by the harness: {n} file(s) saved; all open, nothing named is missing, no column or "
             "value is entirely empty.")
# 4_3: in 04's train runs the model went on for about 20 requests after its outputs already passed
ALL_SAVED = ("\nAll {n} files named in the task are saved and pass the harness's checks. If your asserts pass and the "
             "values follow the task's conventions, call final_answer now; spend more requests only on a value you "
             "know is wrong.")
# 5_6: final_answer in the step in which the skill/helper text first reached the model, or the step after, when the
# outputs were already saved before that text arrived (b2_v5_5_r1, t1-barrier-garch-var: everything was saved by the
# notebook in call 1, the preloaded notes that covered each of its errors arrived with that call's results, and it
# finished in call 2). Held once per run for this reason, together with the output-check hold when both apply.
GUIDANCE_HELD = ("The skill notes above arrived after you wrote your outputs: check your code against them (units, "
                 "scaling, the helper functions listed) and rerun, then finish.")
MAX_HOLDS = 2  # 6_2: final_answer held at most twice, the second time only for problems not held before
GUIDANCE_STEPS = 2  # requests after the delivery step in which a final_answer is held: the next one and the one after
FINISH_HELD = ("Not finished: the saved outputs do not match what the task states:\n{items}\nFix them in your script and save again, "
               "then call final_answer(\"done\").")
SALVAGED = ("Your {tool} call was cut at the output limit; its first {n} complete lines were saved to {path}. Continue "
            "with append_file(\"{path}\", ...), starting from the line after: {line}; then run it.")
SESSION_HINT = ("[The notebook reports only the top-level statement, not the line inside a function where it failed. "
                "Put this computation in a script (write_file with run=true) to see the failing line.]")
# 6_11: the repeated-error breaker. In r71 (v6_10) about 13 of 45 failing units spent their last requests on one error:
# stable-residual fixed "Passing a set as an indexer" one line at a time, six runs in a row (a set used at six places);
# 13f re-edited the line of "invalid literal for int() with base 10: ''" five times without printing the value; mc-greek
# had one unterminated string at two places. A failed run's signature is its exception type and message with numbers
# and paths masked; when it matches 2 of the last SAME_ERROR_RUNS runs, the result quotes the failing line with its
# neighbours (read from the script) and asks for a different approach. A SyntaxError shows its lines the first time.
SAME_ERROR_RUNS = 3
SAME_ERROR_MAX_CHARS = 900
CONTEXT_BEFORE, CONTEXT_AFTER, CONTEXT_WIDTH = 2, 2, 100
SYNTAX_ERRORS = ("SyntaxError", "IndentationError", "TabError")
ANY_FRAME = re.compile(r'^\s*File "([^"]+)", line (\d+)(?:, in |$)')  # a SyntaxError's frame has no ", in ..."
TOOLS_REPEAT_MARK = re.compile(r"\n\[same error as before at line \d+: your edit did not reach the cause\]")
SAME_ERROR_HEAD = "\n[Same error again: {count} of your last {runs} runs failed with {error}]"
SAME_LINE = " It fails at line {line} of {name} again, so the last edit did not reach the cause:"
OTHER_LINE = (" It now fails at line {line} of {name} (before: line {prev}): the same mistake is in more than one place. "
              "Use search_file to find every line with that pattern and fix them all in one edit (replace_all=true), or "
              "fix the object where it is made:")
SAME_ADVICE = ("Do not repeat the same kind of edit. Change approach: just before that line, print the type, dtype, shape "
               "and a few values (repr) of each object it uses, or rewrite that block a different way.")
SYNTAX_ADVICE = ("Do not repeat the same kind of edit: look in these lines for an unclosed quote or bracket or a wrong "
                 "indent, and rewrite the whole block with edit_file.")
SYNTAX_LINES = "\n[Lines around line {line} of {name}:]\n{context}"
# 7_21c: the failing region of a first-time runtime error. In r76-r87, a failed run was followed by a read_file of the
# model's own script 178 times in failing runs (121 of them then edited; the run's traceback names only the one line),
# and 70 of the 113 edits that could be located lay within 12 lines before to 5 after the traceback's line in the
# script: that read cost a request each time. The note shows those lines as they are now, so the edit can follow at once
# (the syntax-error and same-error notes keep their 2 lines either side).
FAIL_BEFORE, FAIL_AFTER, FAIL_WIDTH, FAIL_MAX_CHARS = 12, 5, 200, 2400
FAIL_LINES = ("\n[Lines {first}-{last} of {name} as it is now, around line {line} where it failed (marked >); "
              "edit_file can take its old_text from these, with no need to read them again:]\n{context}")


def fail_lines_note(path: str | pathlib.Path, line: int) -> tuple[str, int, int] | None:
    """FAIL_LINES for a script's failing line: (note, first, last), the window narrowed until it fits FAIL_MAX_CHARS;
    None when the script cannot be read or has no such line."""
    try:
        total = len(pathlib.Path(path).read_text(encoding="utf-8", errors="replace").splitlines())
    except OSError:
        return None
    if not 1 <= line <= total:
        return None
    for before, after in ((FAIL_BEFORE, FAIL_AFTER), (8, 3), (4, 2), (1, 1)):
        context = script_context(path, line, before, after, FAIL_WIDTH)
        if context and len(context) <= FAIL_MAX_CHARS:
            first, last = max(1, line - before), min(total, line + after)
            return (FAIL_LINES.format(first=first, last=last, name=pathlib.Path(path).name, line=line,
                                      context=context), first, last)
    return None
# 6_11: save early. In r71 fx-carry reached the time cap with 8 of 13 named files unsaved and 13f ended with 7 of 8
# missing. At half the requests (the half-budget note's point) or half the time, with named files still unsaved, one note
# names them and asks for all of them now; it replaces the plain half-budget note.
SAVE_EARLY_LEFT = 12  # requests left: the same point as BUDGET_NOTES[12]
SAVE_EARLY_TIME_SHARE = 0.5  # share of the loop's time (HARD_UNIT_SEC - 60 s) after which the note is due
SAVE_EARLY_NAMES = 8  # most file names listed
SAVE_EARLY = ("\n[Budget] {why}, and {k} of {n} files named in the task are not saved yet: {names}. Write every remaining "
              "file now: append a short section (run=true) that saves each one from what your script has computed so "
              "far, even if some values are approximate or partial (computed, never made-up placeholders); then refine "
              "the values.")
WIDENED_MARK = re.compile(r"\[lines (\d+-\d+) asked for; widened to (\d+-\d+)")  # 7_11a: tools.widen_window fired
# 7_11a: text mode runs the script so far. In r69-r75, 30 of 104 failing runs had a text-mode chain of 3 or more
# replies (17 of 4 or more; 1 of 51 passing runs had one), adding about 250 lines per reply that nothing ran until the
# block closed: yield-curve wrote 2,187 lines in 9 replies, none of it run, its first two files computed at line ~177 and
# never saved, and the time cap came first; 13f, dupire and fomc ended their chains with a first run that failed after
# 500+ lines. Now each cut part after which the script parses is run at once (t1_runner keeps the variables, so the
# next part runs only its new lines): files are saved as their sections arrive. A failure ends text mode (tools are
# needed to fix it), and so does a chain of TEXT_CHAIN_MAX cut replies (passing runs' scripts: median 185 lines, p90
# 324, max 748; one text reply is about 250).
TEXT_CHAIN_MAX = 4
TEXT_PART_RAN = "the part so far ran without an error (output above)"
TEXT_PART_FAILED = ("\nThat reply was cut at the output limit: its {n} complete lines were added to {name} (now {total} "
                    "lines). The script so far parses, so the harness ran it, and it fails (above). Plain-text mode has "
                    "ended: fix that error with edit_file(..., run=true) first, then add the rest with append_file "
                    "(run=true), at most about 80 lines per call.")
TEXT_CHAIN_NOTE = ("\n[Size] {name} is now {total} lines after {k} plain-text parts in a row, longer than a solution "
                   "needs. Plain-text mode has ended: finish the script now with append_file (run=true), at most about "
                   "80 lines per call, {rest}.")


def mask_message(message: str) -> str:
    """An exception message with its numbers and paths masked, so the same error with new values matches."""
    text = re.sub(r"\(detected at line \d+\)", "", message)
    text = re.sub(r"(?:[A-Za-z]:)?(?:[\\/][\w.\-]+){2,}", "<path>", text)
    text = re.sub(r"\d+(?:\.\d+)?(?:[eE][-+]?\d+)?", "#", text)
    return " ".join(text.split())[:160]


def run_failure(text: str, dirs: tuple[pathlib.Path, ...]) -> dict | None:
    """The last traceback in a failed run's text: {kind, message, key, path, line}; path and line are the innermost
    frame in the model's own files (a file in one of dirs), or None. None when the text has no traceback."""
    lines = text.splitlines()
    i = toolbox._message_start(lines)
    if i is None or i >= len(lines):
        return None
    if lines[i].startswith("FAILED AT ") and i + 1 < len(lines):  # tools.shorten_message's line before a long message
        i += 1
    found = re.match(r"^([A-Za-z_][\w.]*)(?::\s*(.*))?$", lines[i])
    if not found:
        return None
    kind, message = found.group(1), (found.group(2) or "").strip()
    start = max(k for k, line in enumerate(lines[:i]) if line.startswith(toolbox.TRACEBACK_START))
    own = {os.path.normcase(os.path.abspath(str(d))) for d in dirs}
    path, number = None, None
    for line in lines[start + 1:i]:
        frame = ANY_FRAME.match(line)
        if frame and os.path.normcase(os.path.dirname(os.path.abspath(frame.group(1)))) in own:
            path, number = frame.group(1), int(frame.group(2))
    return {"kind": kind, "message": message, "key": f"{kind}: {mask_message(message)}", "path": path, "line": number}


def script_context(path: str | pathlib.Path, line: int, before: int = CONTEXT_BEFORE, after: int = CONTEXT_AFTER,
                   width: int = CONTEXT_WIDTH) -> str:
    """Lines line-before .. line+after of a script, numbered, the failing one marked with '>'; "" if unreadable."""
    try:
        rows = pathlib.Path(path).read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return ""
    if not 1 <= line <= len(rows):
        return ""
    shown = []
    for k in range(max(1, line - before), min(len(rows), line + after) + 1):
        code = rows[k - 1].rstrip()
        shown.append(f"{'>' if k == line else ' '}{k:5}  {code if len(code) <= width else code[:width] + '...'}")
    return "\n".join(shown)


def same_error_note(found: dict, count: int, runs: int, prev_line: int | None, script: pathlib.Path) -> str:
    """The breaker's note (at most SAME_ERROR_MAX_CHARS characters)."""
    error = f"{found['kind']}: {found['message']}" if found["message"] else found["kind"]
    error = error if len(error) <= 120 else error[:120] + "..."
    head = SAME_ERROR_HEAD.format(count=count, runs=runs, error=error)
    advice = SYNTAX_ADVICE if found["kind"] in SYNTAX_ERRORS else SAME_ADVICE
    line, path = found["line"], found["path"] or str(script)
    if not line:
        return (head + " " + advice)[:SAME_ERROR_MAX_CHARS]
    name = pathlib.Path(path).name
    where = (SAME_LINE.format(line=line, name=name) if prev_line in (None, line)
             else OTHER_LINE.format(line=line, name=name, prev=prev_line))
    for before, after, width in ((CONTEXT_BEFORE, CONTEXT_AFTER, CONTEXT_WIDTH), (1, 1, 80), (0, 0, 80)):
        context = script_context(path, line, before, after, width)
        note = head + where + ("\n" + context if context else "") + "\n" + advice
        if len(note) <= SAME_ERROR_MAX_CHARS:
            return note
    return note[:SAME_ERROR_MAX_CHARS]


def session_error_note(error: str, code: str) -> str:
    """For an error in notebook code (from 3_6): the code lines that mention a name or key quoted in the error message
    (at most 3, numbered; none when the message names nothing), then SESSION_HINT. Errors from run_file scripts
    already carry their traceback and get nothing; nor do refusals, whose own message says what to do."""
    if "ScriptFailed" in error or "Code execution failed" not in error:
        return ""
    if "too long for one call" in error or "the edit would break" in error:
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


READ_RESULT_CHARS = 8000  # 6_5: read_file / search_file results keep this much, whole lines from the start


def cap_read(text: str, limit: int = READ_RESULT_CHARS) -> str:
    """A read result cut on whole lines from the start (a read is asked for a range; its tail is not a traceback)."""
    if len(text) <= limit:
        return text
    kept = text[:limit].rsplit("\n", 1)[0]
    return kept + f"\n...[{len(text) - len(kept)} more characters: read on with a later offset]"


def cap_text(text: str, limit: int = OBSERVATION_CHARS) -> str:
    """Keep the head and, mostly, the tail (where a traceback ends) of a long observation."""
    if len(text) <= limit:
        return text
    head = limit // 5
    return text[:head] + f"\n...[{len(text) - limit} characters cut]...\n" + text[-(limit - head):]


def short_result(content: str, body_chars: int) -> str:
    """An older tool message in short form: the start and end of its result (the first body_chars characters), then
    any LOADED text in full; its closing <system-reminder> is dropped (that step's notes are stale)."""
    body, tail = content[:body_chars], content[body_chars:]
    loaded = tail[:tail.rfind(REMINDER_OPEN)] if REMINDER_OPEN in tail else tail
    cut = len(body) - OLD_HEAD_CHARS - OLD_TAIL_CHARS
    if cut > 100:  # shortening a result barely over the limit would save nothing
        body = body[:OLD_HEAD_CHARS] + SHORTENED.format(n=cut) + body[-OLD_TAIL_CHARS:]
    return body + loaded


def request_view(messages: list[dict], body_chars: dict[int, int], keep: int = KEEP_FULL_STEPS) -> list[dict]:
    """The messages as sent: tool results of the last `keep` steps (assistant replies with tool calls) in full, older
    ones shortened (SWE-agent: collapsing observations older than 5 steps scored 18.0% vs 15.0% for the full history;
    our late requests got slow and one run hit the watchdog at 585 s). The system and task messages, assistant
    messages and their tool calls, and user notes are never changed. A copy: the stored history stays complete.
    body_chars maps a tool message's index to the length of its result before the closing text."""
    steps = [i for i, m in enumerate(messages) if m["role"] == "assistant" and m.get("tool_calls")]
    if len(steps) <= keep:
        return messages
    first_full = steps[-keep]
    return [dict(m, content=short_result(m["content"], body_chars[i]))
            if i < first_full and m["role"] == "tool" and i in body_chars else m
            for i, m in enumerate(messages)]


log = support.log
AGENT_DIR = pathlib.Path(__file__).resolve().parent  # holds the helpers package; on the scripts' import path too


def run_seed() -> int | None:
    """The harness's QFBENCH_SEED as an integer, sent with every request (rule 4: pin the seed where the API
    supports it); None when it is unset or not a number."""
    try:
        return int(os.environ["QFBENCH_SEED"])
    except (KeyError, ValueError):
        return None


HELPER_IMPORT = re.compile(r"^\s*from\s+helpers\.(\w+)\s+import\s+(?:\(([^)]*)\)|([^\n#]+))", re.M)


def save_trace(messages: list[dict], workdir: pathlib.Path) -> None:
    """Development only, off unless AGENT_TRACE_DIR is set (never on the platform): the full message history as
    trace.json and the work directory's scripts under scripts/, so a run's code can be read after the container
    is gone. Never raises."""
    folder = os.environ.get("AGENT_TRACE_DIR")
    if not folder:
        return
    try:
        root = pathlib.Path(folder)
        (root / "scripts").mkdir(parents=True, exist_ok=True)
        (root / "trace.json").write_text(json.dumps(messages, indent=1, default=str), encoding="utf-8")
        for script in workdir.glob("*.py"):
            (root / "scripts" / script.name).write_text(script.read_text(encoding="utf-8", errors="replace"),
                                                        encoding="utf-8")
    except Exception as exc:
        log(f"trace not saved: {type(exc).__name__}: {exc}")


def helpers_used(workdir: pathlib.Path) -> str:
    """4_4, for monitoring only: 'options.bs_price, risk.var_historical' from the from-imports of the scripts in the
    work directory at the end of the run, so a run's log shows whether the loaded helpers were used."""
    used: set[str] = set()
    try:
        for script in workdir.glob("*.py"):
            for group, inside, line in HELPER_IMPORT.findall(script.read_text(encoding="utf-8", errors="replace")):
                names = (inside or line).replace("\n", " ").split(",")
                used.update(f"{group}.{n.split(' as ')[0].strip()}" for n in names if n.strip())
    except OSError:
        pass
    return ", ".join(sorted(used))


HELPER_FRAME = re.compile(r'File "[^"]*/helpers/(\w+)\.py", line \d+, in (\w+)')


def log_helper_error(exc: Exception) -> None:
    """4_4, for monitoring only: a failed run whose traceback passes through the helpers package is logged with the
    helper function and the error's last line, so the logs show helper misuse or helper bugs."""
    text = str(exc)
    frames = HELPER_FRAME.findall(text)
    if frames:
        group, function = frames[-1]
        last = next((line for line in reversed(text.splitlines()) if line.strip()), "")[:160]
        log(f"helper error: {group}.{function}: {last}")


def usage_counts(response) -> tuple[int | None, int | None]:
    """(completion tokens, reasoning tokens) of a reply from response.usage; None for what the route did not send."""
    usage = getattr(response, "usage", None)
    completion = getattr(usage, "completion_tokens", None) if usage is not None else None
    details = getattr(usage, "completion_tokens_details", None) if usage is not None else None
    if isinstance(details, dict):
        reasoning = details.get("reasoning_tokens")
    else:
        reasoning = getattr(details, "reasoning_tokens", None) if details is not None else None
    return (completion if isinstance(completion, int) else None,
            reasoning if isinstance(reasoning, int) else None)


def usage_line(completion: int | None, reasoning: int | None, finish) -> str:
    """'usage: 812 tokens (530 reasoning), finish tool_calls'; the parts the route did not report are left out."""
    if completion is None:
        size = "unknown tokens" if reasoning is None else f"unknown tokens ({reasoning} reasoning)"
    else:
        size = f"{completion} tokens" + (f" ({reasoning} reasoning)" if reasoning is not None else "")
    return f"usage: {size}, finish {finish}"


def text_replaces(code: str, before: str) -> bool:
    """6_9: whether a text-mode block is a whole new script (written over the old one) rather than the next part:
    there is no script yet, or the block starts with imports and either defines again a top-level function or class
    the script already has or starts with the script's own first line."""
    if not before.strip():
        return True

    def first_line(src):
        return next((ln for ln in src.splitlines() if ln.strip() and not ln.lstrip().startswith("#")), "")

    first = first_line(code)
    if not re.match(r"(?:import |from \S+ import )", first):
        return False  # 6_10: a continuation (also of a script cut inside a block, which does not parse yet)
    old = set(re.findall(r"^(?:async def|def|class) (\w+)", before, re.M))
    new = set(re.findall(r"^(?:async def|def|class) (\w+)", code, re.M))
    return bool(old & new) or first.strip() == first_line(before).strip()


def code_from_text(text: str, before: str, cut: bool) -> tuple[str, bool] | None:
    """6_9: the code of the first ```python (or bare ```) block of a plain-text reply and whether the block was closed.
    For an unclosed block (a cut reply), its complete lines (6_10: even when they end inside a def; the next block
    continues it). Also code with no fence, after prose, in tool-call markup or in a JSON tool call written as text.
    None when there is no code. `before` (the script so far) is kept for the callers' signature."""
    m = re.search(r"```(?:python|py)?[^\n]*\n", text)
    if m is not None:
        body = text[m.end():]
        end = body.find("```")
        closed = end >= 0
        code = body[:end] if closed else body
    elif "<parameter=content>" in text:  # 6_9: the tool-call markup written as text (qwen3_coder format)
        body = text.split("<parameter=content>", 1)[1].lstrip("\n")
        end = body.find("</parameter>")
        closed = end >= 0
        code = body[:end] if closed else body
    elif re.search(r'"(?:content|code)"\s*:\s*"', text):  # 6_9: a JSON tool call written as text
        body = text[re.search(r'"(?:content|code)"\s*:\s*"', text).end():]
        raw = re.match(r'(?:[^"\\]|\\.)*', body, re.S).group(0)
        closed = body[len(raw):len(raw) + 1] == '"'
        raw = re.sub(r"\\u[0-9a-fA-F]{0,3}$", "", raw)  # a \u escape cut mid-way
        try:
            code = json.loads('"' + raw + '"')
        except ValueError:
            return None
    else:
        start = re.search(r"^(?:import |from \S+ import |def |class |#!)", text, re.M)
        if start is None:
            return None
        code, closed = text[start.start():], not cut  # 6_9: raw code with no fence (after any prose)
    if not closed or cut:
        # 6_10: every complete line is kept, even when the cut fell inside a def or loop (6_9 kept only the prefix
        # that parsed: r70 fama-french kept 1 of ~300 lines when a long function was cut); the next block continues it
        lines = code.splitlines(keepends=True)
        if lines and not lines[-1].endswith("\n"):
            lines = lines[:-1]  # the last line was cut mid-way
        code = "".join(lines)
    return (code, closed) if code.strip() else None


def text_mode_script(last: pathlib.Path | None, workdir: pathlib.Path) -> pathlib.Path:
    """6_10: the script a text-mode block goes to: the last script written, unless that was a scratch or cross-check
    script (test*, check*, verify*, ...; r70 swap-curve sent three blocks of its solution into test_original2.py),
    then solve.py if it exists, else the newest other script, else solve.py."""
    if last is not None and not support.AUX_SCRIPT.match(last.name):
        return last
    main = workdir / "solve.py"
    if main.is_file():
        return main
    others = sorted((p for p in workdir.glob("*.py") if not support.AUX_SCRIPT.match(p.name)),
                    key=lambda p: p.stat().st_mtime)
    return others[-1] if others else main


def script_parses(source: str) -> bool:
    """6_10: whether a script (or the script so far) is complete Python."""
    import ast

    try:
        ast.parse(source)
        return True
    except (SyntaxError, ValueError):
        return False


def reasoning_settings(deep: bool = False) -> dict:
    """The reasoning switches sent with every request: low effort, and a cap on the thinking tokens (the route
    enforces it; without it 36 of 154 replies in twelve runs of version 02 hit the 4,000-token limit).
    AGENT_LOW_EFFORT=0 turns low effort off; AGENT_REASONING_BUDGET overrides the cap, 0 sends none.
    7_11: deep=True (a deep-reasoning turn) drops low effort and uses DEEP_REASONING_BUDGET
    (AGENT_DEEP_REASONING_BUDGET overrides; 0 turns deep turns off)."""
    kwargs: dict = {}
    if os.environ.get("AGENT_LOW_EFFORT", "1") != "0" and not deep:
        kwargs["low_effort"] = True
    body: dict = {}
    try:
        budget = int(os.environ.get("AGENT_DEEP_REASONING_BUDGET", str(DEEP_REASONING_BUDGET)) if deep else
                     os.environ.get("AGENT_REASONING_BUDGET", str(REASONING_BUDGET)))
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
        _, self.always, self.cards, self.bodies = support.load_skills()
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
        if name in getattr(self, "always", ()):
            return f"{name} always applies: its text is already in your instructions."  # 5_1: was an error
        if name not in self.bodies:
            raise ValueError(f"no skill {name!r}; skills: {', '.join(sorted(self.bodies))}")
        return self._add(f"skill:{name}", f"SKILL {name}", support.shown(self.bodies[name]))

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
        skills = {name: f"{cards.get(name, '')}\n{support.indexed(body)}" for name, body in library.bodies.items()}
        groups = {}
        if library.helpers is not None:
            card_line = {line.split(":", 1)[0].strip("- ").strip(): line
                         for line in library.helpers.cards().splitlines() if ":" in line}
            groups = {g: card_line.get(g, "") + "\n" + library.helpers.index(g) for g in library.helpers.GROUPS}
        load_skills, load_groups, candidates = retrieve.pick(instruction, skills, groups)
        # 5_10: a third skill gives way to the helper groups when all of them do not fit the load budget
        # (t1-geometric-mean-reverting-jd: three skills took 28k characters and helpers:processes, whose ou_moments
        # has the jump variance the model then got wrong, was refused); it is named in the ALSO CLOSE line instead
        size = {s: len(support.shown(library.bodies[s])) for s in load_skills}
        need = sum(size.values()) + sum(len(library.helpers.index(g)) for g in load_groups) if library.helpers else 0
        while len(load_skills) > 2 and need > LOAD_BUDGET_CHARS - library.used:
            extra = load_skills.pop()
            need -= size[extra]
            candidates = [extra] + [c for c in candidates if c != extra]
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
    if candidates and load_skills:
        library.queue.append(f"ALSO CLOSE: skill {' or '.join(candidates)}. If the loaded skill does not fit the "
                             "task, load this one with load_skill.")
    elif candidates:
        library.queue.append(f"SKILLS THAT MAY FIT: {' or '.join(candidates)}. Load the one that fits with "
                             "load_skill.")


# --- the tools the model sees (OpenAI function schemas) ---

# 4_8: the model sees the tool names and argument keys of its training data (OpenCode/Claude Code style write, edit,
# read, grep and finish; NeMo-Skills' stateful_python_code_exec); its agent RL rewarded exact names and keys. Inside
# the harness (logs, notes logic, tests) the old names stay; outward() and inward_call() translate at the boundary,
# and the old names are still accepted.
OUTWARD_NAMES = {"write_file": "write", "edit_file": "edit", "read_file": "read", "search_file": "grep",
                 "final_answer": "finish", "python": "stateful_python_code_exec"}
INWARD_NAMES = {v: k for k, v in OUTWARD_NAMES.items()}
OUTWARD_KEYS = {"path": "file_path", "old_text": "old_string", "new_text": "new_string", "answer": "message"}
OUTWARD_TOOL_KEYS = {"search_file": {"text": "pattern"}}  # keys renamed for one tool only
OUTWARD_TEXT = [(re.compile(r"\bwrite_file\b"), "write"), (re.compile(r"\bedit_file\b"), "edit"),
                (re.compile(r"\bread_file\b"), "read"), (re.compile(r"\bsearch_file\b"), "grep"),
                (re.compile(r"\bfinal_answer\b"), "finish"),
                (re.compile(r"\bpython\(code\)"), "stateful_python_code_exec(code)"),
                (re.compile(r"\bold_text\b"), "old_string"), (re.compile(r"\bnew_text\b"), "new_string")]


def outward(text: str) -> str:
    """Harness text as the model sees it: tool names and argument keys in the trained form."""
    for pattern, new in OUTWARD_TEXT:
        text = pattern.sub(new, text)
    return text


def tool_keys(internal: str) -> dict[str, str]:
    return {**OUTWARD_KEYS, **OUTWARD_TOOL_KEYS.get(internal, {})}


def outward_specs(specs: list[dict]) -> list[dict]:
    """The tool list as sent: trained names, argument keys and wording."""
    out = []
    for spec in specs:
        fn = spec["function"]
        keys = tool_keys(fn["name"])
        params = fn["parameters"]
        props = {keys.get(k, k): dict(v, description=outward(v.get("description", ""))) if "description" in v else v
                 for k, v in params["properties"].items()}
        out.append({"type": "function", "function": {
            "name": OUTWARD_NAMES.get(fn["name"], fn["name"]), "description": outward(fn["description"]),
            "parameters": dict(params, properties=props, required=[keys.get(k, k) for k in params["required"]])}})
    return out


def inward_call(name: str, raw):
    """(internal tool name, arguments) for a call in the trained form; old names and keys pass through."""
    internal = INWARD_NAMES.get(name, name)
    try:
        args = json.loads(raw or "{}")
    except ValueError:
        return internal, raw  # cut or broken: handled as before
    if not isinstance(args, dict):
        return internal, raw
    back = {v: k for k, v in tool_keys(internal).items()}
    return internal, {back.get(k, k) if back.get(k, k) not in args else k: v for k, v in args.items()}


def _fn(name: str, description: str, properties: dict, required: list[str]) -> dict:
    return {"type": "function", "function": {"name": name, "description": description, "parameters": {
        "type": "object", "properties": properties, "required": required}}}


PATH = {"type": "string", "description": "File path; a relative path is taken from the work directory."}
RUN = {"type": "boolean", "description": "A .py script is run after the change (as run_file) and its output returned "
                                         "in the same result; run=false skips the run.", "default": True}
TOOL_SPECS = {
    "write_file": _fn(
        "write_file",
        "Create a new file with the given content. A .py file is then run in full Python and its output (or its "
        "traceback) is returned, so writing and running cost one call. At most 8,000 "
        "characters (about 200 lines) per call: write a longer script in parts with append_file. An existing .py "
        "script is replaced; to fix part of it, edit_file is cheaper. Scripts "
        "go in the work folder, not the output folder. Save each output file in the section that computes it, so "
        "partial work counts.",
        {"path": PATH, "content": {"type": "string", "description": "The text of the file (at most 8,000 characters)."},
         "run": RUN},
        ["path", "content"]),
    "append_file": _fn(
        "append_file",
        "Append content to the end of a file (created if missing). Use it to write a long script in sections over "
        "several replies, at most 8,000 characters (about 200 lines) per call. A .py file then runs only the new "
        "lines, with the variables, functions and imports of the earlier lines kept from its last successful run "
        "(an edit of an earlier line runs the whole script), and its output is returned. Save each output file in "
        "the section that computes it, so partial work counts.",
        {"path": PATH, "content": {"type": "string",
                                   "description": "The text to add at the end of the file (at most 8,000 characters)."},
         "run": RUN},
        ["path", "content"]),
    "edit_file": _fn(
        "edit_file",
        "Replace old_text with new_text in an existing file. old_text must match the file exactly, indentation "
        "included, and occur once (unless replace_all=true); differences in trailing spaces, quotes and dashes are "
        "forgiven. An edit that would break a .py file that parses is refused. Returns the edited lines, numbered. A .py "
        "file is then run and its output appended.",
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
        "of a script before editing it. A script whose every line came from your own write_file and append_file calls "
        "is not sent again from line 1 (your calls hold its text): use search_file or an offset.",
        {"path": PATH,
         "offset": {"type": "integer", "description": "Lines to skip from the start.", "default": 0},
         "limit": {"type": "integer", "description": "How many lines to return.", "default": 200}},
        ["path"]),
    "search_file": _fn(
        "search_file",
        "Find code in a file: return the numbered lines that contain text (a plain, case-sensitive substring), each "
        "with context lines around it (at most 30 matches). Use it to find a function, a variable, a key or an error "
        "line before editing, instead of paging through a file with read_file.",
        {"path": PATH,
         "text": {"type": "string", "description": "The text to look for, for example \"def compute_\" or \"to_json\"."},
         "context": {"type": "integer", "description": "Lines to show before and after each match.", "default": 2}},
        ["path", "text"]),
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
           "old_str": ("old_text",), "new_str": ("new_text",), "pattern": ("text",), "query": ("text",)}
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
        shown = sorted(tool_keys(name).get(k, k) for k in params)  # 4_8: the keys as the model sees them
        return args, [], (f"{name} has no field {', '.join(changing)}; its fields are {', '.join(shown)}. "
                          "To add to a file use append_file; to change part of one use edit_file.")
    return out, extra, ""


def as_bool(value) -> bool:
    return value.strip().lower() in {"true", "1", "yes"} if isinstance(value, str) else bool(value)


class Toolset:
    """Runs one tool call: returns the result text for the model and logs '[smol] tool <name> <path> <outcome>'."""

    def __init__(self, task_dir: pathlib.Path, workdir: pathlib.Path, library: Library,
                 out: pathlib.Path | None = None) -> None:
        self.fns = toolbox.make_tools(task_dir, workdir, RUN_TIMEOUT_SEC, (str(AGENT_DIR),), out)
        run_file = self.fns["run_file"]

        def run_in_time(path, timeout=None):
            """4_6: a script run never outlasts the unit. In a train run of 4_5 a rerun took the Black-Scholes
            example past the 585 s watchdog: the run stops while RUN_RESERVE_SEC remain, so the loop can still end
            with the outputs saved so far."""
            left = HARD_UNIT_SEC - WATCHDOG_MARGIN_SEC - RUN_RESERVE_SEC - (time.monotonic() - PROCESS_START)
            if left < 5:
                raise TimeoutError("run_file: not run: too little time is left in this task; the outputs already "
                                   "saved are kept. Call final_answer.")
            return run_file(path, timeout=min(float(timeout or RUN_TIMEOUT_SEC), RUN_TIMEOUT_SEC, left))

        self.fns["run_file"] = run_in_time
        self.library = library
        self.ran_ok = False  # a script has run to the end at least once (run=true or run_file)
        self.workdir = workdir
        self.script: pathlib.Path | None = None  # the last .py file written, appended or edited (for the cut note)
        self.runs: list[tuple[str, int | None] | None] = []  # 6_11: (error key, line) per script run, None when it ran
        self.deep_next = False  # 7_11: the same error came back: the next request reasons deeply
        session = {"open": self.fns["open"], "run_file": self.fns["run_file"], "edit_file": self.fns["edit_file"]}
        if library.bodies:
            session["load_skill"] = library.load_skill
        if library.helpers is not None:
            session["load_helpers"] = library.load_helpers
        self.notebook = Notebook(session)
        self.impl = {"write_file": self.fns["write_file"], "append_file": self.fns["append_file"],
                     "edit_file": self.fns["edit_file"], "run_file": self.fns["run_file"],
                     "python": self.notebook, "read_file": self.fns["read_file"],
                     "search_file": self.fns["search_file"], "load_skill": library.load_skill,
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

    def after_run(self, target: str, failure: str | None) -> str:
        """6_11: record one script run (failure: the ScriptFailed text, None when it ran) and return the note for its
        result: the repeated-error breaker when the same error ends 2 of the last SAME_ERROR_RUNS runs, else for a
        SyntaxError the lines around the reported line; "" otherwise."""
        script = pathlib.Path(target)
        script = script if script.is_absolute() else self.workdir / script
        found = run_failure(failure, (self.workdir, script.parent)) if failure is not None else None
        before = [r for r in self.runs[-(SAME_ERROR_RUNS - 1):] if r is not None]
        self.runs.append((found["key"], found["line"]) if found else None)
        if found is None:
            return ""
        matches = [r for r in before if r[0] == found["key"]]
        if matches:
            count = len(matches) + 1
            runs = min(len(self.runs), SAME_ERROR_RUNS)
            log(f"note: same error again ({found['key'][:80]!r}; {count} of the last {runs} runs; "
                f"line {found['line']}, before {matches[-1][1]})")
            self.deep_next = True  # 7_11
            return same_error_note(found, count, runs, matches[-1][1], script)
        if found["kind"] in SYNTAX_ERRORS and found["line"]:
            path = found["path"] or str(script)
            context = script_context(path, found["line"])
            if context:
                log(f"note: lines around the syntax error at line {found['line']} shown")
                return SYNTAX_LINES.format(line=found["line"], name=pathlib.Path(path).name, context=context)
        if found["kind"] not in SYNTAX_ERRORS and found["line"] and found["path"]:  # 7_21c
            shown = fail_lines_note(found["path"], found["line"])
            if shown:
                note, first, last = shown
                log(f"note: lines {first}-{last} around the failing line {found['line']} of "
                    f"{pathlib.Path(found['path']).name} shown")
                return note
        return ""

    def run_failed(self, target: str, exc: Exception) -> str:
        """The text of a failed script run, with the after_run note (which replaces tools' shorter repeat mark)."""
        text = f"ERROR: {exc}"
        note = self.after_run(target, str(exc) if isinstance(exc, toolbox.ScriptFailed) else None)
        if note.startswith(SAME_ERROR_HEAD[:12]):
            text = TOOLS_REPEAT_MARK.sub("", text)
        return text + note

    def call_checked(self, name: str, args: dict) -> str:
        # 4_4: a .py script runs unless the call says run=false; a defaulted run is skipped silently for other files
        asked = "run" in args
        run = as_bool(args.pop("run", True)) if name in {"write_file", "append_file", "edit_file"} else False
        if asked and not run:
            log(f"tool {name}: run=false given")
        if "replace_all" in args:
            args["replace_all"] = as_bool(args["replace_all"])
        fn = self.impl[name]
        target = str(args.get("path") or args.get("name") or args.get("group") or "-")
        try:
            inspect.signature(fn).bind(**args)
        except TypeError as exc:
            keys = tool_keys(name)  # 4_8: the keys as the model sees them
            params = ", ".join(keys.get(k, k) for k in TOOL_SPECS[name]["function"]["parameters"]["properties"])
            got = ", ".join(sorted(keys.get(k, k) for k in args)) or "none"
            log(f"tool {name} {target} error (bad arguments: got {got}; {exc})")
            return (f"ERROR: {name} takes ({params}), run included where listed; it received ({got}): {exc}. "
                    "Nothing was done.")
        try:
            result = str(fn(**args))
            if name == "edit_file" and toolbox.SPLIT_SHIFT_MARK in result:  # 7_21c
                log(f"note: edit_file {target}: first line and the lines after it re-indented separately")
            self.ran_ok = self.ran_ok or name == "run_file"
            if name == "run_file":
                self.after_run(target, None)
            if name in ("write_file", "append_file", "edit_file") and target.endswith(".py"):
                path = pathlib.Path(target)
                self.script = path if path.is_absolute() else self.workdir / path
        except REFUSALS as exc:
            log(f"tool {name} {target} refused: {str(exc)[:160]!r}")
            return f"REFUSED: {exc}"
        except Exception as exc:
            log(f"tool {name} {target} error ({type(exc).__name__}): {str(exc)[:160]!r}")
            log_helper_error(exc)
            if name == "run_file" and isinstance(exc, toolbox.ScriptFailed):
                return self.run_failed(target, exc)
            return f"ERROR: {type(exc).__name__}: {exc}" if not isinstance(exc, toolbox.ScriptFailed) else f"ERROR: {exc}"
        if not run:
            widened = WIDENED_MARK.search(result) if name == "read_file" else None  # 7_11a
            log(f"tool {name} {target} ok" + ("; pointed to the model's own calls" if name == "read_file"
                                             and "\nNothing was read." in result else "")
                + (f"; read window widened from lines {widened.group(1)} to {widened.group(2)}" if widened else "")
                + ("; offset counted from the end" if name == "read_file" and "counts from the end" in result
                   else ""))
            if name in ("write_file", "append_file") and target.endswith(".py"):
                # FX carry appended nine sections without running any, then ran out of time at the first run
                return result + NOT_RUN_NOTE
            return result
        if not target.endswith(".py"):
            log(f"tool {name} {target} ok" + ("; run skipped (not .py)" if asked else ""))
            return result + ("\n(run=true ignored: only .py scripts are run)" if asked else "")
        try:
            output = self.fns["run_file"](target)
        except REFUSALS as exc:
            log(f"tool {name} {target} ok; run refused")
            return f"{result}\nThe run was refused: {exc}"
        except Exception as exc:
            log(f"tool {name} {target} ok; run error ({type(exc).__name__})")
            log_helper_error(exc)
            return f"{result}\n--- run of {pathlib.Path(target).name} failed ---\n{self.run_failed(target, exc)}"
        self.after_run(target, None)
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
    global HARD_UNIT_SEC
    if "AGENT_HARD_CAP_SEC" not in os.environ:  # 6_8: the card's limit, capped at CARD_CAP_SEC
        card = support.card_timeout(task_dir) if (task_dir / "card.toml").is_file() else None
        if card is not None and card != support.DEFAULT_TIMEOUT_SEC:  # a card we could not read keeps 600 s
            HARD_UNIT_SEC = float(max(300, min(card, CARD_CAP_SEC)))
    log(f"time limit for this unit: {HARD_UNIT_SEC:.0f} s")
    missing = [k for k in ("MODEL_ENDPOINT", "MODEL_TOKEN", "MODEL_NAME") if not os.environ.get(k)]
    if missing:
        log(f"missing environment: {', '.join(missing)}; no model call made")
        return 0
    WATCHDOG.append(start_watchdog(task_dir, out, HARD_UNIT_SEC - WATCHDOG_MARGIN_SEC
                                   - (time.monotonic() - PROCESS_START)))
    import openai

    calls = {"n": 0, "seed": run_seed(), "retry_wait": 0.0}
    client = openai.OpenAI(base_url=os.environ["MODEL_ENDPOINT"].rstrip("/") + "/v1", api_key=os.environ["MODEL_TOKEN"],
                           max_retries=0, timeout=300)  # an SDK retry would cost a request slot
    settings = {"model": os.environ["MODEL_NAME"], "max_tokens": MAX_OUTPUT_TOKENS,
                "temperature": float(os.environ.get("AGENT_TEMPERATURE", "1.0")), "top_p": 0.95,
                "extra_body": reasoning_settings()}

    def request(messages: list[dict], tool_specs: list[dict], text_turn: bool = False, deep: str = ""):
        """Every model request goes through here: the cap, the seed, and no tool_choice (the route's default). 6_9: a
        text-mode turn sends tool_choice "none" and thinking off (the code comes back as plain text). 7_11: deep
        (the reason, e.g. "plan") sends the deep-reasoning settings."""
        if calls["n"] + calls.get("lost", 0) >= MAX_REQUESTS:
            raise RuntimeError("request budget used")
        calls["n"] += 1
        deep = deep if not text_turn and reasoning_settings(deep=True).get("reasoning_budget") else ""
        log(f"request {calls['n']}" + (" (text mode)" if text_turn else "") + (f" (deep reasoning: {deep})" if deep
                                                                               else ""))
        kwargs = dict(settings, messages=messages, tools=tool_specs)
        if deep:
            kwargs["extra_body"] = reasoning_settings(deep=True)
        if text_turn:
            kwargs["tool_choice"] = "none"
            kwargs["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}
        if calls["seed"] is not None:  # the harness's seed, for reproducible reruns where the route honours it
            try:
                return send(seed=calls["seed"], **kwargs)
            except openai.BadRequestError as exc:  # refused before admission: it used no request slot
                log(f"the model route refused the request with a seed ({str(exc)[:120]}); continuing without it")
                calls["seed"] = None
        return send(**kwargs)

    def send(**kwargs):
        """4_15: one model request; a refusal for a transient reason (429, 5xx, a dropped connection) is retried after
        a wait (the server's Retry-After when it sends one, else RETRY_WAITS), within RETRY_TOTAL_SEC per run and never
        when the hard cap is near. A refused request was not served, so it does not count against MAX_REQUESTS."""
        transient = (openai.RateLimitError, openai.InternalServerError, openai.APIConnectionError)
        for attempt in range(len(RETRY_WAITS) + 1):
            try:
                return client.chat.completions.create(**kwargs)
            except openai.APITimeoutError:
                raise  # it may have been served: not retried
            except transient as exc:
                wait = RETRY_WAITS[min(attempt, len(RETRY_WAITS) - 1)]
                try:
                    wait = min(60.0, float(exc.response.headers.get("retry-after")))
                except Exception:
                    pass
                left = HARD_UNIT_SEC - (time.monotonic() - PROCESS_START)
                if (attempt >= len(RETRY_WAITS) or calls["retry_wait"] + wait > RETRY_TOTAL_SEC
                        or left - wait < RETRY_RESERVE_SEC):
                    raise
                wait *= 1 + RETRY_JITTER * random.random()
                calls["retry_wait"] += wait
                if not isinstance(exc, openai.RateLimitError):  # 6_8: a served failure may count as admitted
                    calls["lost"] = calls.get("lost", 0) + 1
                log(f"transient error ({type(exc).__name__}: {str(exc)[:80]}); retrying in {wait:.0f}s")
                time.sleep(wait)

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
    shown_instruction = support.real_input_paths(instruction, task_dir)  # 6_5: /app/data/x -> the real path
    task = (f"TASK SPECIFICATION:\n{shown_instruction}\n\nINPUT FILES, by the paths to read them from (the task text may "
            f"name other paths, such as /app/data/...; use these), with previews:\n"
            f"{support.describe_inputs(task_dir)}\n\nWork directory: {workdir}\n"
            f"Output directory for deliverables: {out} (the task text may write it as /output: same directory)")
    system = SYSTEM_PROMPT.replace("{instructions}", INSTRUCTIONS + support.environment_note() + library.cards_block()
                                   + (f"\n\nSKILLS THAT ALWAYS APPLY:\n{notes}" if notes else ""))
    messages: list[dict] = [{"role": "system", "content": outward(system)}, {"role": "user", "content": task}]
    preload(library, instruction)  # its text goes out with the results of call 1
    input_names = frozenset(p.name for p in support.input_files(task_dir))  # never reported as missing outputs
    start = time.monotonic()
    state: dict = {"load_reminders": 0, "silent": 0, "outputs": None, "held": False, "salvage": None,
                   "told_nothing_saved": False, "told_late": False, "budget_told": set(), "cuts": 0,
                   "reads": 0, "reads_told_at": 0}
    tokens = {"completion": 0, "reasoning": 0, "seconds": 0.0}  # totals over the replies (4_3, from 4_2)
    named_files = support.named_outputs(instruction, input_names)  # in the task's order
    body_chars: dict[int, int] = {}  # tool message index -> length of its result before the closing text

    def cut_note() -> str:
        """The lost-call note: with the state of the script being built when there is one, else CUT_NOTE."""
        script = toolset.script
        if script is None or not script.is_file():
            return CUT_NOTE
        lines, last_line = toolbox.script_state(script)
        return CUT_SCRIPT_NOTE.format(name=script.name, lines=lines, last=last_line or "(blank)")

    def closing(cut: bool, no_call: bool) -> str:
        """What follows this step's results: the loaded text in full, then one system reminder. A cut reply whose
        cut call was salvaged gets no cut note here: its tool result says what happened."""
        loaded = library.take()
        extra = LOADED_MARK + loaded if loaded else ""  # kept in full when its step's result is shortened
        # 5_6: the first text that carries a skill's notes (helper lists alone do not count), and whether outputs
        # were saved before it arrived
        if "=== SKILL " in loaded and "guidance_at" not in state:
            state["guidance_at"] = calls["n"]
            state["guidance_after_outputs"] = bool(support.output_state(out))
        left = MAX_REQUESTS - calls["n"]
        seconds = max(0, int(HARD_UNIT_SEC - 60 - (time.monotonic() - start)))  # the loop stops 60 s before the cap
        note = f"\nSteps left: {left} of {MAX_REQUESTS}; about {seconds} s left."
        if state["reads"] >= READ_STREAK and state["reads"] - state["reads_told_at"] >= READ_STREAK:
            missing_now = [n for n in named_files if not (out / n).exists()]
            if missing_now:
                state["reads_told_at"] = state["reads"]
                note = READ_NOTE.format(n=state["reads"], k=len(missing_now)) + note
                log(f"note: {state['reads']} reading steps in a row")
        # 6_11: save early, once, at half the requests or half the time, while named files are missing; it takes the
        # place of the plain half-budget note
        elapsed = time.monotonic() - start
        half_time = elapsed >= SAVE_EARLY_TIME_SHARE * (HARD_UNIT_SEC - 60)
        if named_files and not state.get("told_save_early") and (left <= SAVE_EARLY_LEFT or half_time):
            unsaved = [n for n in named_files if not (out / n).exists()]
            if unsaved:
                state["told_save_early"] = True
                state["budget_told"].add(SAVE_EARLY_LEFT)
                why = ("Half of your requests are used" if left <= SAVE_EARLY_LEFT
                       else f"Half of your time is used (about {seconds} s left)")
                names = ", ".join(unsaved[:SAVE_EARLY_NAMES]) + (
                    f" and {len(unsaved) - SAVE_EARLY_NAMES} more" if len(unsaved) > SAVE_EARLY_NAMES else "")
                note = SAVE_EARLY.format(why=why, k=len(unsaved), n=len(named_files), names=names) + note
                log(f"note: save-early ({len(unsaved)} of {len(named_files)} named files unsaved; "
                    f"{left} requests left, {elapsed:.0f}s used)")
        due =[k for k in BUDGET_NOTES if left <= k and k not in state["budget_told"]]
        if due:  # only the most urgent one when several fall due at once
            state["budget_told"].update(due)
            note = BUDGET_NOTES[min(due)] + note
            log(f"note: budget note at {left} requests left")
        if (not library.loaded and state["load_reminders"] < LOAD_REMINDERS
                and (library.bodies or library.helpers is not None)):
            state["load_reminders"] += 1
            note = LOAD_REMINDER + note
            log(f"note: nothing loaded yet, reminder {state['load_reminders']} added")
        if no_call and not cut:
            note = NO_CALL_NOTE + note
        if cut:
            note = cut_note() + note
            log("note: reply cut at the token limit")
        if state["cuts"] >= CUT_STREAK:  # 4_4: write_file is held back from the next request
            stem = toolset.script.stem if toolset.script is not None else "solve"
            note = CUT_NO_WRITE.format(n=state["cuts"], stem=stem) + note
            log(f"note: {state['cuts']} cut replies in a row; write_file not offered")
        saved = support.output_state(out)
        if saved and saved != state["outputs"]:  # the outputs changed in this step: check the plain facts
            state["outputs"] = saved
            problems = support.output_problems(out, instruction, input_names, task_dir=task_dir)
            if problems:
                note = OUTPUT_PROBLEMS.format(items="\n".join(f"- {p}" for p in problems)) + note
                log(f"note: output check found {len(problems)} problem(s): {problems[:3]}")
            else:
                note = OUTPUT_OK.format(n=len(saved)) + (ALL_SAVED.format(n=len(named_files)) if named_files
                                                          else "") + note
                log(f"note: output check ok ({len(saved)} file(s))")
                # 5_3: once, when the outputs first pass, a task parameter the script never uses (barrier VaR left
                # out n_contracts); report only, never a hold
                if not state.get("told_params") and toolset.script is not None and toolset.script.exists():
                    state["told_params"] = True
                    try:
                        unused = support.unused_params(toolset.script.read_text(encoding="utf-8"),
                                                       support.params_json(task_dir), instruction)
                    except Exception as exc:  # a check of ours never ends the run
                        unused = []
                        log(f"unused-params check skipped: {type(exc).__name__}: {exc}")
                    if unused:
                        note = "\n" + "\n".join(unused) + note
                        log(f"note: {len(unused)} unused task parameter(s)")
        # The named-file count, only where it changes a decision (FX carry ran six sections that saved nothing, and
        # the output check, which speaks only after a change, never said so): once after the first script run that
        # left every named file unsaved, and once when few requests remain with files still missing.
        missing = [name for name in named_files if not (out / name).exists()]
        if named_files and toolset.ran_ok and len(missing) == len(named_files) and not state["told_nothing_saved"]:
            state["told_nothing_saved"] = True
            note = NOTHING_SAVED.format(n=len(named_files), names=", ".join(named_files), first=named_files[0]) + note
            log("note: a script ran but no named file is saved yet")
        if named_files and missing and MAX_REQUESTS - calls["n"] <= LATE_LEFT and not state["told_late"]:
            state["told_late"] = True
            note = LATE_MISSING.format(k=len(missing), n=len(named_files), names=", ".join(missing),
                                       first=missing[0]) + note
            log(f"note: {len(missing)} named file(s) still missing with few requests left")
        script = toolset.script
        if (named_files and missing and MAX_REQUESTS - calls["n"] <= RESCUE_LEFT and not state.get("told_rescue")
                and script is not None):
            kept = toolbox.kept_state(workdir, script)
            if kept and kept.get("vars"):
                state["told_rescue"] = True
                shown = ", ".join(f"{name} ({kind})" for name, kind in list(kept["vars"].items())[:RESCUE_VARS]
                                  if not name.startswith("_"))
                note = RESCUE.format(k=len(missing), names=", ".join(missing), script=script.name, vars=shown) + note
                log(f"note: rescue offered with {len(kept['vars'])} kept variable(s)")
        return extra + REMINDER_OPEN + note + REMINDER_CLOSE

    def guidance_due() -> bool:
        """5_6: final_answer within GUIDANCE_STEPS requests of the step whose results first carried the skill/helper
        text, with outputs saved before that text arrived, and not held for this reason before."""
        at = state.get("guidance_at")
        return (at is not None and state.get("guidance_after_outputs", False) and not state.get("guidance_held")
                and 0 < calls["n"] - at <= GUIDANCE_STEPS)

    def _hold_key(problem: str) -> str:
        """A problem's text with its numbers masked, so the same finding with new values counts as held before."""
        return re.sub(r"-?\d[\d.,eE+-]*", "#", problem)

    def finish_held() -> str | None:
        """Hold the first final_answer once if a file the task names is missing, empty or does not open (a run that
        ends there scores zero), while at least 3 requests and some time remain. Values are not judged here. 5_6: also
        once when the skill notes arrived after the outputs were written and the model finishes right away
        (guidance_due); one hold carries both texts when both apply. Returns the hold text, or None to finish."""
        if MAX_REQUESTS - calls["n"] < 3 or time.monotonic() - start > HARD_UNIT_SEC - 120:
            return None
        holds = state.get("holds", 0)
        can_hold = holds < MAX_HOLDS
        fatal = [] if not can_hold else [p for p in support.output_problems(out, instruction, input_names,
                                                                            task_dir=task_dir)
                                         if support.holds_finish(p)]  # 5_1: also the spec audit
        if can_hold:  # 5_12: lints of the scripts themselves (convexity taken twice, fresh draws per bump)
            try:
                fatal += support.script_problems(sorted(workdir.glob("*.py")), instruction)
            except Exception as exc:  # a check of ours never ends the run
                log(f"script lint skipped: {type(exc).__name__}: {exc}")
            # 6_1: a VaR task whose confidence level never enters the script (t1-barrier-garch-var, fix_v5_12_r1:
            # portfolio_var saved as a variance; the unused-param note said so and the model kept it)
            if support.RISK_TASK.search(instruction) and toolset.script is not None and toolset.script.exists():
                try:
                    unused = support.unused_params(toolset.script.read_text(encoding="utf-8"),
                                                   support.params_json(task_dir), instruction)
                except Exception as exc:
                    unused = []
                    log(f"unused-params check skipped: {type(exc).__name__}: {exc}")
                fatal += [u + " — a VaR at a confidence level uses it (z or quantile at that level)" for u in unused
                          if re.search(r"confidence|level|quantile|alpha", u.split("'")[1] if "'" in u else u)]
        # 6_2: a second hold, only for problems not held before (the first hold's fix often left another bug: a unit
        # failing on 2-3 independent mistakes passed none of them after one hold, fix61_v6_1_r1)
        seen = state.setdefault("held_items", set())
        fatal = [p for p in fatal if _hold_key(p) not in seen]
        guidance = guidance_due()
        if guidance:
            state["guidance_held"] = True
            log(f"final_answer held: the skill text arrived (step {state['guidance_at']}) after the outputs were saved")
        if not fatal:
            return GUIDANCE_HELD if guidance else None
        state["held"] = True
        state["holds"] = holds + 1
        seen.update(_hold_key(p) for p in fatal)
        log(f"final_answer held back ({state['holds']} of {MAX_HOLDS}): {fatal}")
        state["deep_next"] = True  # 7_11: the next request reasons about the held findings
        return (FINISH_HELD.format(items="\n".join(f"- {p}" for p in fatal))
                + ("\n" + GUIDANCE_HELD if guidance else ""))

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
        while calls["n"] + calls.get("lost", 0) < MAX_REQUESTS:
            if time.monotonic() - start > HARD_UNIT_SEC - 60:
                log("time cap reached: stopping")
                break
            specs = toolset.specs()
            if MAX_REQUESTS - calls["n"] <= FINISH_LEFT:  # 4_3: the finish phase
                specs = [spec for spec in specs if spec["function"]["name"] in FINISH_TOOLS]
            elif (MAX_REQUESTS - calls["n"] <= WRITE_ONLY_LEFT and named_files
                  and any(not (out / name).exists() for name in named_files)):
                # 6_4: named files still missing near the end: only the tools that save something (27 runs that
                # ran out spent ~10 of 24 requests reading; several saved their first file at request 17-24 or never)
                specs = [spec for spec in specs if spec["function"]["name"] in FINISH_TOOLS]
                if not state.get("told_write_only"):
                    state["told_write_only"] = True
                    log("note: files missing with few requests left; only writing tools offered")
            if state["cuts"] >= CUT_STREAK:  # 4_4: after repeated cuts, no whole-file writes
                specs = [spec for spec in specs if spec["function"]["name"] != "write_file"]
            sent = time.monotonic()
            # 7_13: no deep "plan" turn on request 1 (r78: it cut the first reply in 7 of 83 runs, which then wrote
            # the script blind in text mode; 8 failing runs stopped by request 10, against 3 without it)
            deep = ("same error" if toolset.deep_next else
                    "held" if state.pop("deep_next", False) else "")  # 7_11
            toolset.deep_next = False
            response = request(request_view(messages, body_chars), outward_specs(specs),
                               text_turn=bool(state.get("text_mode")), deep=deep)
            took = time.monotonic() - sent
            choice = response.choices[0]
            completion, reasoning = usage_counts(response)
            tokens["completion"] += completion or 0
            tokens["reasoning"] += reasoning or 0
            tokens["seconds"] += took
            log(usage_line(completion, reasoning, choice.finish_reason) + f", {took:.1f}s")
            reply = choice.message
            cut = choice.finish_reason == "length"
            tool_calls = list(reply.tool_calls or [])
            thought = getattr(reply, "reasoning_content", None) or (reply.model_extra or {}).get("reasoning_content")
            # 4_9: under both names, as NVIDIA's evaluator replays it (newer vLLM reads "reasoning")
            has_thought = isinstance(thought, str) and thought.strip()
            assistant: dict = {"role": "assistant", "content": reply.content or "",
                               **({"reasoning_content": thought, "reasoning": thought} if has_thought else {})}
            if not tool_calls:
                text = reply.content or ""
                script = text_mode_script(toolset.script, workdir)
                # 7_12: also a reply that is not in text mode but carries a code block of 8+ lines and no tool call
                # (r76 form4: after text mode the model kept answering in plain text; two such replies ended the run
                # at request 5 of 25)
                block = re.search(r"```(?:python|py)\s*\n((?:.*\n){8,})", text)
                if block and not state.get("text_mode"):
                    log("note: a reply without a tool call carries a code block; it is used as a text-mode block")
                if (state.get("text_mode") or block) and text.strip():  # 6_9: the code came back as plain text
                    before = script.read_text(encoding="utf-8") if script.is_file() else ""
                    got = code_from_text(text, before, cut)
                    if got is not None:
                        code, closed = got
                        tool = "write_file" if text_replaces(code, before) else "append_file"
                        if tool == "append_file":  # 7_16: the repeated last lines mark the join
                            code, overlap = drop_overlap(code, before)
                            if overlap:
                                log(f"text mode: {overlap} repeated line(s) at the join dropped")
                        done = closed and not cut
                        # 6_10: text is not a tool call, so the 8,000-character cap on tool writes does not apply
                        # (r70: 13k-character blocks were trimmed or refused); the script runs once the block closes
                        cap, toolbox.ACCEPT_WRITE_CHARS = toolbox.ACCEPT_WRITE_CHARS, 10 ** 7
                        try:
                            result = toolset.call(tool, {"path": str(script), "content": code, "run": done})
                        finally:
                            toolbox.ACCEPT_WRITE_CHARS = cap
                        result = result.replace(NOT_RUN_NOTE, "")
                        n_lines = len(code.splitlines())
                        log(f"text mode: {n_lines} lines via {tool} to {script.name}"
                            + ("" if done else "; the reply was cut, continuing in text mode"))
                        state["silent"], state["cuts"], state["salvage"] = 0, 0, None
                        messages.append({"role": "assistant", "content": f"```python\n{code}```"})
                        if not done:
                            last_line = next((ln for ln in reversed(code.splitlines()) if ln.strip()), "")[:80]
                            now = script.read_text(encoding="utf-8") if script.is_file() else code
                            parses = script_parses(now)
                            where = ("it parses so far" if parses else
                                     "it ends inside an open block, so continue that block at the same indentation")
                            total = len(now.splitlines())
                            state["text_chain"] = state.get("text_chain", 0) + 1
                            ran, failed = "not run yet", False
                            if parses and not result.startswith(("REFUSED", "ERROR")):
                                # 7_11a: run the script so far (only its new lines when the last run kept its state)
                                output = toolset.call("run_file", {"path": str(script)})
                                failed = output.startswith(("ERROR", "REFUSED"))
                                result += f"\n--- run of {script.name} so far ({total} lines) ---\n{output}"
                                ran = "it failed when run" if failed else TEXT_PART_RAN
                                log(f"text mode: the script so far parses ({total} lines) and was run: "
                                    + ("failed; text mode ended" if failed else "ok"))
                            if failed:
                                state["text_mode"] = False
                                note = TEXT_PART_FAILED.format(n=n_lines, name=script.name, total=total)
                            elif state["text_chain"] >= TEXT_CHAIN_MAX:
                                state["text_mode"] = False
                                unsaved = [f for f in named_files if not (out / f).exists()]
                                rest = ("first closing the block that is still open, " if not parses else "") + (
                                    "with the code that saves the files not saved yet: " + ", ".join(
                                        unsaved[:SAVE_EARLY_NAMES]) if unsaved else
                                    "with the code that saves every output and checks it")
                                note = TEXT_CHAIN_NOTE.format(name=script.name, total=total, k=state["text_chain"],
                                                              rest=rest)
                                log(f"text mode: {state['text_chain']} cut parts in a row ({total} lines); "
                                    "text mode ended")
                            else:
                                note = TEXT_CONTINUE_NOTE.format(n=n_lines, name=script.name, last=tail_lines(now),
                                                                 total=total, where=where, ran=ran)
                        else:
                            state["text_mode"] = False
                            note = TEXT_DONE_NOTE.format(name=script.name, ran=" and run")
                        if not state["text_mode"]:
                            state["text_chain"] = 0
                        messages.append({"role": "user",
                                         "content": outward(cap_text(result) + note + closing(False, no_call=False))})
                        continue
                if cut and not state.get("text_mode"):  # 6_9: the next request asks for plain text
                    state["text_mode"] = True
                    before = script.read_text(encoding="utf-8") if script.is_file() else ""
                    last_line = next((ln for ln in reversed(before.splitlines()) if ln.strip()), "")[:80]
                    how = (f"appends it to {script.name}" if before.strip() else f"writes it as {script.name}")
                    where = (f"{script.name} has {len(before.splitlines())} lines, ending with:\n{tail_lines(before)}\n"
                             "Start your block by repeating those last lines exactly, then continue with the new code "
                             "(the harness joins on the repeated lines; a block that starts with the imports and "
                             "defines its functions again replaces the script)."
                             if before.strip() else "Start the script.")
                    log("note: reply cut at the token limit; the next request asks for plain text (text mode)")
                    state["cuts"] = 0
                    state["text_chain"] = 0  # 7_11a: cut text-mode parts in a row
                    state["silent"] = 0
                    last = messages[-1]
                    content = last["content"]
                    at = content.rfind(REMINDER_OPEN)
                    base = content[:at] if at >= 0 and content.endswith(REMINDER_CLOSE) else content
                    note = TEXT_MODE_NOTE.format(name=script.name, how=how, where=where)
                    messages[-1] = dict(last, content=base + outward(note + closing(False, no_call=False)))
                    continue
                if state.get("text_mode"):
                    log(f"text mode: no usable code in the reply; it starts {text[:80]!r}")
                if state.get("text_mode") and not cut:  # no code block in a text-mode reply: back to tools
                    state["text_mode"] = False
                state["cuts"] = state["cuts"] + 1 if cut else 0
                state["silent"] = 0 if cut else state["silent"] + 1
                log(f"reply without a tool call ({len(reply.content or '')} characters of text; "
                    f"finish_reason {choice.finish_reason})")
                if state["silent"] >= SILENT_REPLIES:
                    log(f"{SILENT_REPLIES} replies in a row without a tool call: stopping")
                    break
                state["salvage"] = None
                # 4_9: no new user message (the chat template drops all earlier reasoning before the last user
                # message): the reply is not kept, and the note replaces the closing reminder of the last message
                last = messages[-1]
                content = last["content"]
                at = content.rfind(REMINDER_OPEN)
                base = content[:at] if at >= 0 and content.endswith(REMINDER_CLOSE) else content
                messages[-1] = dict(last, content=base + outward(closing(cut, no_call=True)))
                continue
            state["silent"] = 0
            state["salvage_now"] = None
            state["cuts"] = 0
            state["text_mode"] = False  # 6_9: a tool call ends text mode
            history_calls, results, finished = [], [], False
            for i, tc in enumerate(tool_calls):
                call_id = tc.id or f"call_{calls['n']}_{i}"
                sent_name, raw = tc.function.name, tc.function.arguments
                name, args = inward_call(sent_name, raw)  # 4_8: internal name and keys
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
                    result = toolset.call(name, args)
                    finished = name == "final_answer"
                history_calls.append({"id": call_id, "type": "function",  # as the model sent it
                                      "function": {"name": sent_name, "arguments": history_raw}})
                # 6_5: a read keeps its lines (35 of 49 reads in runs that ran out lost the lines asked for to the
                # 1,500-character cut, then edit_file failed on them: ~60 requests across 18 runs)
                results.append((call_id, cap_read(result) if name in ("read_file", "search_file")
                                else cap_text(result)))
            assistant["tool_calls"] = history_calls
            messages.append(assistant)
            # 5_5: count steps that only read; any write, edit, append or run ends the streak
            if tool_calls and all(inward_call(tc.function.name, "{}")[0] in READ_TOOLS for tc in tool_calls):
                state["reads"] += 1
            else:
                state["reads"], state["reads_told_at"] = 0, 0
            if finished:
                break
            now = state.pop("salvage_now", None)
            if now is None:
                state["salvage"] = None
            else:
                last = state["salvage"]
                state["salvage"] = (now, last[1] + 1 if last and last[0] == now else 1)
            tail = outward(closing(cut and now is None, no_call=False))
            # 6_9: the model's own idea (asked directly): tell it how close a write came to the output limit, so the
            # next one is shorter before it gets cut and lost
            if (completion or 0) >= SIZE_WARN_TOKENS and any(
                    inward_call(tc.function.name, "{}")[0] in ("write_file", "append_file", "edit_file")
                    for tc in tool_calls):
                tail = outward(SIZE_NOTE.format(used=completion, limit=MAX_OUTPUT_TOKENS)) + tail
                log(f"note: that reply used {completion} of {MAX_OUTPUT_TOKENS} output tokens")
            for k, (call_id, text) in enumerate(results):
                text = outward(text)
                messages.append({"role": "tool", "tool_call_id": call_id,
                                 "content": text + (tail if k == len(results) - 1 else "")})
                body_chars[len(messages) - 1] = len(text)
    finally:
        log(f"helpers used by the scripts: {helpers_used(workdir) or 'none'}")  # 4_4: are the helpers used at all?
        save_trace(messages, workdir)
        log(f"requests used: {calls['n']}; elapsed {time.monotonic() - start:.0f}s; "
            f"tokens: {tokens['completion']} completion ({tokens['reasoning']} reasoning), "
            f"{tokens['seconds']:.0f}s waiting for the model; "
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
    # 7_15: a script the model starts itself (subprocess.run from the notebook) imports helpers too; before, only the
    # harness's own runs set PYTHONPATH (spread-option r78 retyped a helper by hand after its import failed)
    paths = [str(AGENT_DIR)] + [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p]
    os.environ["PYTHONPATH"] = os.pathsep.join(dict.fromkeys(paths))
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
