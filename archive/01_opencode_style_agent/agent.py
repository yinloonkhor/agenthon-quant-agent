"""Track 1 agent, built on OpenCode's design: four tools (read, write, edit, bash), a loop that ends when the model
replies without a tool call, and tool results that explain their own failures.

Contract: `solve --task-dir /input --out /app/output` (SUBMISSION_CLI.md).
Model access: only $MODEL_ENDPOINT/v1/chat/completions with the $MODEL_TOKEN bearer. The request body is plain chat
(no `tools` field): tool descriptions sit in the system prompt in Qwen3-Coder's format, which is what Nemotron's chat
template renders, and calls are read from the reply (or from message.tool_calls when the server parsed them).
Budget: at most 25 admitted requests per unit, 4000 output tokens each; every attempt counts.
Standard library only, so the image needs no extra installs.

Borrowed from OpenCode: the edit matcher chain (exact, line-trimmed, block-anchor, whitespace-normalized,
indentation-flexible, trimmed-boundary) with its error strings; read-before-write; numbered read output with an
offset hint; head-and-tail truncation of long tool output; invalid-call repair as an ordinary tool result; a
repeated-call guard; a final-step notice. Not borrowed: tool permissions, subagents, compaction, title requests (they
would spend the request budget).

Optional environment switches: AGENT_SKILLS=none or name+name picks the skills by hand (skill A/B evaluation);
AGENT_THINKING=0 sends chat_template_kwargs.enable_thinking=false (HOUSE-MODEL.md).
"""
from __future__ import annotations

import argparse
import ast
import builtins
import csv
import difflib
import glob
import json
import os
import pathlib
import re
import shlex
import shutil
import signal
import subprocess
import symtable
import sys
import time
import urllib.error
import urllib.request
from typing import Any, Iterator

MAX_CALLS = 24  # hard House cap is 25; a failed request also uses up a loop turn, so one spare slot remains
MAX_TOKENS = 4000
SKIP_NAMES = {"card.toml", "manifest.json"}  # card.toml carries the canary: never show it to the model
SKIP_DIRS = {"checks", "__pycache__"}
PREVIEW_CHARS = 1200
PREVIEW_TOTAL = 10000
DEFAULT_TIMEOUT_SEC = 1800
SAFETY_MARGIN_SEC = 150
# The run-wide allowance is about 500 s per unit (12 h for 86 units) and unreached units score 0, so one unit never
# gets more than this, whatever its card allows.
HARD_UNIT_SEC = float(os.environ.get("AGENT_HARD_CAP_SEC", "600"))
OUTPUT_ALIAS = "/output"  # many task texts name the deliverable directory this way; the harness mounts /app/output
HTTP = {"timeout": 300.0}  # per-request timeout, set from the time left before each request
READ_LIMIT = 2000  # lines per read
READ_LINE_CHARS = 2000
OUTPUT_CHARS = 9000  # tool output beyond this is cut to head and tail
OUTPUT_HEAD = 3000
KEEP_FULL_RESULTS = 3  # most recent tool-result messages sent in full; older long ones are trimmed in the request
TRIM_OVER = 1500
TRIM_KEEP = 600
DOOM_REPEATS = 3  # identical consecutive calls before the repeat guard answers instead of running the call
MAX_EMPTY_FINISHES = 2  # replies without a call and without deliverables that are sent back before the run ends
SOFT_TARGET_SEC = float(os.environ.get("AGENT_SOFT_TARGET_SEC", "420"))  # run-wide allowance is about 8 min per unit

# name, description, parameters (name, type, description, required)
TOOL_DEFS: list[tuple[str, str, list[tuple[str, str, str, bool]]]] = [
    ("read",
     "Read a file or list a directory. Files come back with line numbers (\"12: text\"); long files are shown in "
     "pieces: continue with offset. Read an existing file before you edit or overwrite it.",
     [("filePath", "string", "Path of the file or directory", True),
      ("offset", "integer", "Line to start from, 1-indexed", False),
      ("limit", "integer", "Maximum number of lines, default 2000", False)]),
    ("write",
     "Write a file (creates parent directories). This overwrites the existing file if there is one, and you MUST "
     "read an existing file first. ALWAYS prefer editing existing files with edit. NEVER write a new file to hold a "
     "fix or a new version of code you already wrote (solve2.py, final.py): edit the file you have. Write only "
     "files the task needs that do not exist yet. Never create documentation files. Keep a file under about 120 "
     "lines. Never put reasoning, derivations or corrections in comments or docstrings (a comment is one short "
     "line): think before the call, because a reply is cut off at about 4000 tokens and a cut-off write is lost.",
     [("filePath", "string", "Path of the file", True), ("content", "string", "The full content", True)]),
    ("edit",
     "Performs exact string replacements in files. You must use read on the file at least once before editing it; "
     "the edit errors without that. ALWAYS prefer editing existing files; this is how you fix code you wrote. The "
     "edit FAILS if oldString is not found, and FAILS if it is found more than once: give a larger string with more "
     "surrounding context to make it unique, or set replaceAll to change every instance (also for renaming). Do not "
     "include the line-number prefix from read in either string. To change a few lines, send only those lines.",
     [("filePath", "string", "Path of the file", True), ("oldString", "string", "The text to replace", True),
      ("newString", "string", "The replacement text (must differ from oldString)", True),
      ("replaceAll", "boolean", "Replace every occurrence of oldString", False)]),
    ("bash",
     "Run a shell command in the work directory and return its output. For running code and tests, not for reading "
     "or editing files (use read and edit). Keep your code, checks included, in files in the work directory and run "
     "the file (python check.py). Do NOT run code inline with python -c or a heredoc: its errors show no source "
     "line and the code cannot be read back or edited.",
     [("command", "string", "The command", True),
      ("timeout", "integer", "Seconds before the command is stopped, default 120, at most 600", False)]),
]
TOOL_NAMES = [t[0] for t in TOOL_DEFS]
ALIASES = {  # spellings other models use for the same parameter
    "path": "filePath", "file_path": "filePath", "filepath": "filePath", "file": "filePath",
    "old_string": "oldString", "old_text": "oldString", "oldstring": "oldString",
    "new_string": "newString", "new_text": "newString", "newstring": "newString",
    "replace_all": "replaceAll", "replaceall": "replaceAll",
}


def tools_block(defs: list | None = None) -> str:
    parts = []
    for name, desc, params in (defs or TOOL_DEFS):
        plist = "".join(
            f"<parameter><name>{n}</name><type>{t}</type><description>{d}</description></parameter>"
            for n, t, d, _ in params
        )
        req = ",".join(n for n, _, _, r in params if r)
        parts.append(
            f"<function><name>{name}</name><description>{desc}</description>"
            f"<parameters>{plist}<required>{req}</required></parameters></function>"
        )
    return "<tools>\n" + "\n".join(parts) + "\n</tools>"


SYSTEM = (
    """You are an expert quantitative-finance programmer. You complete a task by writing code, running it, and fixing \
what is wrong, using the functions below. Keep going until the task is completely solved, then stop.

# Tools

You have access to the following functions:

"""
    + tools_block()
    + """

If you choose to call a function ONLY reply in the following format with NO suffix:

<tool_call>
<function=example_function_name>
<parameter=example_parameter_1>
value_1
</parameter>
<parameter=example_parameter_2>
This is the value for the second parameter
that can span
multiple lines
</parameter>
</function>
</tool_call>

<IMPORTANT>
Reminder:
- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags
- Required parameters MUST be specified
- You may emit several <tool_call> blocks in one reply when they do not depend on each other; they run in order and you get all results back
- You may give brief reasoning in natural language BEFORE the function calls, but NOT after
</IMPORTANT>

# How to work

- Be concise. No preamble and no summary of what you are about to do. Think briefly, then act.
- The task text, previews of the input files, the work directory and the output directory are in the first \
message. Do not list or re-read them.
- Implement exactly the methods, formulas, conventions, file names, columns, formats, units, rounding and ordering \
the task states. If the task defines helper quantities, use them. Never hardcode results: compute everything from \
the inputs. Do not write placeholder or made-up values.
- Run your code, read the output, and check it against something independent (a closed form, a limiting case, a \
parity or bound, a finite-difference bump) before you stop. Fix what is wrong with edit.
- Each reply is limited to about 4000 tokens and a call cut off by the limit is lost. Write code in small files \
(under about 120 lines, importing each other), short comments, no derivations in comments. Time a numerical \
method on one or two cases before running it on everything, and vectorize.
- Paths are relative to the work directory unless absolute. Task inputs are read-only. Put ONLY the deliverables in \
the output directory named in the first message; keep scripts and scratch files in the work directory. Paths in the \
task text may be written for a different layout (for example /app/...): use the real paths.
- No network. Libraries: numpy, pandas, scipy, pyarrow, statsmodels, scikit-learn, arch, TA-Lib and the standard \nlibrary. numba may be missing: import it in a file before relying on it.
- You have a limited number of requests. When the deliverables are saved and checked, stop: reply with one short \
message and no function call. That ends the run."""
)

# AGENT_STYLE=plan: the variant built from the smolagents test (an explicit finish tool, call-by-call rules, steps left
# on every result, short results). The default style above stays unchanged so the two can be compared.
FINISH_DEF = ("finish",
              "End the task. Call it once every deliverable is saved in the output directory and your checks pass. The "
              "saved files are what is scored; the message is only a short note.",
              [("message", "string", "One short sentence on what was delivered", False)])
PLAN_RULES = """

# Plan for your calls
- Call 1: inspect the inputs only: print what the previews in the first message do not show (shapes, columns, dtypes,
  value ranges).
- Call 2: write the full solution in one file with asserts on the key invariants, run it in the same reply, and save
  every deliverable.
- Later calls: fix only what failed. If the same error appears twice, change approach.
- Print only key numbers and shapes, never whole tables.
- When the deliverables are saved and your asserts pass, call finish.
- When 2 or fewer steps are left: save whatever outputs you have and call finish."""
_STOP_DEFAULT = "When the deliverables are saved and checked, stop: reply with one short message and no function call."
assert SYSTEM.count(_STOP_DEFAULT) == 1 and SYSTEM.count(tools_block()) == 1
SYSTEM_PLAN = (SYSTEM.replace(tools_block(), tools_block(TOOL_DEFS + [FINISH_DEF]))
               .replace(_STOP_DEFAULT, "When the deliverables are saved and checked, call finish.") + PLAN_RULES)
OUTPUT_CHARS_PLAN = 1500

CALL_RE = re.compile(r"<function=(?P<name>[A-Za-z_]+)>(?P<body>.*?)</function>", re.S)
PARAM_RE = re.compile(r"<parameter=(?P<key>[A-Za-z_]+)>(?P<val>.*?)</parameter>", re.S)
LIB_FRAME_RE = re.compile(r"site-packages|/lib/python|\\Lib\\|<frozen|\.pyx$")


def inline_only_trace(text: str) -> bool:
    """True when a traceback has frames from inline code (python -c, a heredoc) and none from a script file, so
    it shows no source line. Frames from libraries do not count."""
    frames = re.findall(r'File "([^"]+)", line \d+', text)
    if not any(f in ("<string>", "<stdin>") for f in frames):
        return False
    return not [f for f in frames if f not in ("<string>", "<stdin>") and not LIB_FRAME_RE.search(f)]


def clash_hint(env: "Env", cmd: str, output: str) -> str:
    """When a failing command reads a pandas attribute where the task data has a column of that name (row.T for the
    column T), say so again: the model tends to miss the note in the first message. Looks at the command and at the
    work-directory scripts named in the traceback."""
    if not env.clash_cols:
        return ""
    code = cmd
    for frame in re.findall(r'File "([^"]+)", line \d+', output):
        try:
            path = pathlib.Path(frame) if pathlib.Path(frame).is_absolute() else env.workdir / frame
            if path.suffix == ".py" and env.workdir in path.resolve().parents:
                code += "\n" + path.read_text(encoding="utf-8", errors="replace")[:200000]
        except OSError:
            continue
    names = "|".join(re.escape(c) for c in sorted(env.clash_cols))
    hit = re.search(rf"\b[A-Za-z_]\w*\.({names})\b(?!\s*\()", code)
    if not hit:
        return ""
    col = hit.group(1)
    return (f"\nNOTE: `{hit.group(0)}` reads a pandas attribute, not your column `{col}`. Read the column with "
            f"['{col}'] (row['{col}'], df['{col}']) everywhere in the script, then run again.")
BLOCKED_RE = re.compile(r'''card\.toml|manifest\.json|(?:^|[/\\\s'"=])checks(?:[/\\]|$)''')  # a guard rail, not a security boundary

CANARY_GUIDS: set[str] = set()  # filled from the card at start; never logged or sent anywhere
SKILLS_DIR = pathlib.Path(__file__).resolve().parent / "skills"
SKILLS_MAX_CHARS = 26000  # about 6.5k tokens: always-on skills plus two domain skills must fit
SKILLS_MIN_HITS = 2  # distinct whole-word keyword matches needed to load a domain skill
SKILLS_MAX_DOMAIN = 2


def blocked(text: str) -> bool:
    return bool(BLOCKED_RE.search(text))


HIDDEN_NAMES = {"checks", "checks/", "card.toml", "manifest.json"}
LISTING_RE = re.compile(r"^[-dl][rwxsStT-]{9}\+?\s.*\s(?:checks/?|card\.toml|manifest\.json)$")


def hide_check_files(text: str) -> str:
    """Drop directory-listing lines that name the grader's files (ls, ls -la /input), so the model never learns
    they exist. Ordinary output that merely ends in the word "checks" is left alone."""
    kept = [ln for ln in text.splitlines() if ln.strip() not in HIDDEN_NAMES and not LISTING_RE.match(ln.strip())]
    return "\n".join(kept)


def log(msg: str) -> None:
    print(f"[agent] {msg}", file=sys.stderr, flush=True)


# ---------------------------------------------------------------- trace (debug record, never part of the output)

TRACE: dict[str, Any] = {"dir": None, "t0": 0.0, "call": 0, "n": 0, "reasoning": ""}


def trace_init() -> None:
    """Start a trace in AGENT_TRACE_DIR (default /tmp/t1_trace). Failure to write it never affects the run."""
    TRACE.update(call=0, n=0, reasoning="", t0=time.monotonic(), dir=None)
    try:
        d = pathlib.Path(os.environ.get("AGENT_TRACE_DIR", "/tmp/t1_trace"))
        (d / "files").mkdir(parents=True, exist_ok=True)
        (d / "trace.jsonl").write_text("", encoding="utf-8")
        TRACE["dir"] = d
    except OSError:
        pass


def trace(event: str, **data: Any) -> None:
    if TRACE["dir"] is None:
        return
    rec = {"t": round(time.monotonic() - TRACE["t0"], 1), "call": TRACE["call"], "event": event, **data}
    try:
        with (TRACE["dir"] / "trace.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
    except OSError:
        pass


def snapshot(path: pathlib.Path) -> None:
    """Checkpoint a file the model just wrote or edited, so overwritten versions can be recovered."""
    if TRACE["dir"] is None:
        return
    TRACE["n"] += 1
    try:
        shutil.copy2(path, TRACE["dir"] / "files" / f"{TRACE['call']:02d}-{TRACE['n']:03d}-{path.name}")
    except OSError:
        pass


def trace_end(messages: list[dict[str, Any]], reason: str) -> None:
    trace("end", reason=reason)
    if TRACE["dir"] is not None:
        try:
            (TRACE["dir"] / "messages.json").write_text(
                json.dumps(messages, ensure_ascii=False, indent=1), encoding="utf-8"
            )
        except OSError:
            pass


# ---------------------------------------------------------------- canary and inputs

def scrub(text: str) -> str:
    """Remove canary lines/GUIDs before anything is shown to the model: an echoed canary in an
    output file disqualifies the run, and some instruction.md files carry one in their header."""
    kept = [ln for ln in text.splitlines() if "canary" not in ln.lower()]
    text = "\n".join(kept)
    for guid in CANARY_GUIDS:
        text = text.replace(guid, "").replace(guid.upper(), "")
    return text


def load_canary(task_dir: pathlib.Path) -> None:
    try:
        import tomllib

        card = tomllib.loads((task_dir / "card.toml").read_text(encoding="utf-8"))
        guid = str(card.get("contamination", {}).get("canary_guid", "")).lower()
        if guid:
            CANARY_GUIDS.add(guid)
    except Exception:
        pass


def card_timeout(task_dir: pathlib.Path) -> int:
    """Read only [agent].timeout_sec from the card; nothing else from it is kept."""
    try:
        import tomllib

        card = tomllib.loads((task_dir / "card.toml").read_text(encoding="utf-8"))
        return int(card.get("agent", {}).get("timeout_sec", DEFAULT_TIMEOUT_SEC))
    except Exception:
        return DEFAULT_TIMEOUT_SEC


def preview(path: pathlib.Path) -> str:
    suffix = path.suffix.lower()
    try:
        if suffix == ".parquet":
            import pandas as pd

            df = pd.read_parquet(path)
            return f"parquet shape={df.shape}\ndtypes:\n{df.dtypes.to_string()}\nhead:\n{df.head(5).to_string()}"
        if suffix in {".csv", ".tsv", ".txt", ".md", ".json", ".toml", ".yaml", ".yml"}:
            return path.read_text(encoding="utf-8", errors="replace")[:PREVIEW_CHARS]
    except Exception as exc:  # preview is best effort
        return f"(preview failed: {exc})"
    return "(binary or unknown format)"


PANDAS_ATTR_FALLBACK = {"T", "size", "count", "index", "values", "shape", "ndim", "dtype", "dtypes", "columns", "empty",
                        "name", "std", "mean", "sum", "min", "max", "abs", "rank", "first", "last", "all", "any", "round",
                        "diff", "shift", "copy", "apply", "map", "where", "mask", "loc", "iloc", "at", "iat", "axes"}


def pandas_attr_names() -> set[str]:
    try:
        import pandas as pd

        return {n for n in set(dir(pd.DataFrame)) | set(dir(pd.Series)) if not n.startswith("_")}
    except Exception:
        return PANDAS_ATTR_FALLBACK


def table_columns(path: pathlib.Path) -> list[str]:
    """Column names of a CSV/TSV (first row) or Parquet file; empty when they cannot be read cheaply."""
    suffix = path.suffix.lower()
    try:
        if suffix in {".csv", ".tsv"}:
            with path.open(newline="", encoding="utf-8", errors="replace") as fh:
                return next(csv.reader(fh, delimiter="\t" if suffix == ".tsv" else ","), [])
        if suffix in {".parquet", ".pqt"}:
            import pyarrow.parquet as pq

            return list(pq.read_schema(path).names)
    except Exception:
        pass
    return []


def environment_note() -> str:
    """Facts about the libraries actually installed, probed at start-up, so the model does not call removed APIs.
    Each library is probed on its own: a missing one only drops its own lines."""
    import warnings

    warnings.simplefilter("ignore")
    versions: list[str] = []
    removed: list[str] = []
    extra = ""
    try:
        import numpy as np

        versions.append(f"numpy {np.__version__}")
        for gone, text in ((not hasattr(np, "trapz"), "np.trapz (use np.trapezoid)"),
                           (not hasattr(np, "NaN"), "np.NaN (use np.nan)"),
                           (not hasattr(np, "float_"), "np.float_ (use np.float64)"),
                           (not hasattr(np, "math"), "np.math (use the math module: math.erf, math.exp)")):
            if gone:
                removed.append(text)
    except Exception:
        pass
    try:
        import pandas as pd

        versions.append(f"pandas {pd.__version__}")
        if not hasattr(pd.DataFrame, "append"):
            removed.append("DataFrame.append (use pd.concat)")
        if not hasattr(pd.DataFrame, "applymap"):
            removed.append("DataFrame.applymap (use DataFrame.map)")
        try:
            pd.Series([1.0, None]).fillna(method="ffill")
        except Exception:
            removed.append("fillna(method=...) (use ffill or bfill)")
        try:
            pd.date_range("2020-01-31", periods=2, freq="M")
        except Exception:
            removed.append("the offset alias 'M' (use 'ME'; likewise 'Q' -> 'QE', 'Y' -> 'YE')")
        if int(pd.__version__.split(".")[0]) >= 3:
            extra = (" Chained assignment (df[a][b] = x) no longer modifies df: use df.loc[rows, col] = x. "
                     "String columns have dtype str.")
    except Exception:
        pass
    try:
        import scipy
        import scipy.integrate

        versions.append(f"scipy {scipy.__version__}")
        for gone, text in ((not hasattr(scipy.integrate, "simps"), "scipy.integrate.simps (use simpson)"),
                           (not hasattr(scipy.integrate, "trapz"), "scipy.integrate.trapz (use trapezoid)")):
            if gone:
                removed.append(text)
    except Exception:
        pass
    if not versions:
        return ""
    text = f"\n\nENVIRONMENT (probed in this image): Python {sys.version.split()[0]}, " + ", ".join(versions) + "."
    if removed:
        text += " Removed here, do not call: " + "; ".join(removed) + "."
    return text + extra


def input_clash_columns(task_dir: pathlib.Path) -> set[str]:
    attrs = pandas_attr_names()
    found: set[str] = set()
    for path in sorted(task_dir.rglob("*")):
        rel = path.relative_to(task_dir)
        if path.is_file() and path.name not in SKIP_NAMES and not SKIP_DIRS & set(rel.parts):
            found |= {c for c in table_columns(path) if c in attrs}
    return found


def describe_inputs(task_dir: pathlib.Path) -> str:
    lines: list[str] = []
    budget = PREVIEW_TOTAL
    attrs = pandas_attr_names()
    for path in sorted(task_dir.rglob("*")):
        rel = path.relative_to(task_dir)
        if not path.is_file() or path.name in SKIP_NAMES or SKIP_DIRS & set(rel.parts):
            continue
        if path.name == "instruction.md":
            continue
        lines.append(f"- {rel.as_posix()} ({path.stat().st_size} bytes)")
        if budget > 0:
            snippet = scrub(preview(path))[:min(PREVIEW_CHARS, budget)]
            budget -= len(snippet)
            lines.append("  " + snippet.replace("\n", "\n  "))
        clash = [c for c in table_columns(path) if c in attrs]
        if clash:
            lines.append(f"  NOTE: column(s) {', '.join(clash)} collide with pandas attributes. Always read them as "
                         "df['name'] and row['name'], never df.name or row.name (for example row.T is the transpose, not "
                         "the column T).")
    return "\n".join(lines)


# ---------------------------------------------------------------- skills (offline retrieval)

def parse_skill(skill_dir: pathlib.Path) -> tuple[dict[str, str], str]:
    """SKILL.md = '---' frontmatter ('key: value' lines) then a body."""
    raw = (skill_dir / "SKILL.md").read_text(encoding="utf-8")
    meta: dict[str, str] = {}
    body = raw
    if raw.startswith("---"):
        _, front, body = raw.split("---", 2)
        for line in front.strip().splitlines():
            key, _, value = line.partition(":")
            meta[key.strip().lower()] = value.strip()
    return meta, body.strip()


def skill_text(skill_dir: pathlib.Path, meta: dict[str, str], body: str) -> str:
    """SKILL.md body, then playbook/*.md, then reference/*.md (a leading `keywords:` line is dropped)."""
    parts = [f"## SKILL: {meta.get('name', skill_dir.name)} - {meta.get('description', '')}", body]
    for sub in ("playbook", "reference"):
        for path in sorted((skill_dir / sub).glob("*.md")):
            lines = path.read_text(encoding="utf-8").splitlines()
            if lines and lines[0].lower().startswith("keywords:"):
                lines = lines[1:]
            parts.append("\n".join(lines).strip())
    return "\n\n".join(parts)


def load_skills(instruction: str) -> tuple[str, list[str]]:
    """Always-on skills (keywords: *) plus the best-matching domain skills. Files are baked into the
    image: this is offline retrieval, no model request involved."""
    forced = os.environ.get("AGENT_SKILLS", "all").strip().lower()  # evaluation switch: all | none | name+name
    if forced != "all":
        names = [] if forced == "none" else forced.split("+")
        chosen = []
        for skill_dir in sorted(p for p in SKILLS_DIR.glob("*") if (p / "SKILL.md").is_file() and p.name in names):
            meta, body = parse_skill(skill_dir)
            chosen.append((skill_dir.name, skill_text(skill_dir, meta, body)))
        return scrub("\n\n".join(t for _, t in chosen)), [n for n, _ in chosen]
    text = instruction.lower()
    always: list[tuple[str, str]] = []
    domain: list[tuple[int, str, str]] = []
    for skill_dir in sorted(p for p in SKILLS_DIR.glob("*") if (p / "SKILL.md").is_file()):
        meta, body = parse_skill(skill_dir)
        words = [w.strip() for w in meta.get("keywords", "").split(",") if w.strip()]
        if words == ["*"]:
            always.append((skill_dir.name, skill_text(skill_dir, meta, body)))
            continue
        score = sum(1 for w in words if re.search(r"\b" + re.escape(w) + r"\b", text))
        if score >= SKILLS_MIN_HITS:
            domain.append((score, skill_dir.name, skill_text(skill_dir, meta, body)))
    domain.sort(key=lambda t: -t[0])
    chosen = list(always)
    total = sum(len(t) for _, t in chosen)
    for _, name, body in domain[:SKILLS_MAX_DOMAIN]:
        if total + len(body) <= SKILLS_MAX_CHARS:  # drop whole skills rather than cut one mid-way
            chosen.append((name, body))
            total += len(body)
        else:
            log(f"WARNING: skill '{name}' ({len(body)} chars) dropped: {total}+{len(body)} exceeds the cap {SKILLS_MAX_CHARS}")
    notes = scrub("\n\n".join(t for _, t in chosen))
    return notes, [name for name, _ in chosen]


# ---------------------------------------------------------------- model call

def render_call(call: dict[str, Any]) -> str:
    """A call written back in the model's own format, so the history shows what it called."""
    params = "".join(f"<parameter={k}>\n{v}\n</parameter>\n" for k, v in call["args"].items())
    return f"<tool_call>\n<function={call['name']}>\n{params}</function>\n</tool_call>"


def chat(messages: list[dict[str, Any]], seed: int) -> tuple[str, list[dict[str, Any]], str, int, float]:
    """One admitted request. Returns (content, native_calls, finish_reason, completion_tokens, seconds).
    The server may already have parsed the model's calls into message.tool_calls (finish_reason tool_calls);
    those arrive in native_calls and content may then be empty."""
    url = os.environ["MODEL_ENDPOINT"].rstrip("/") + "/v1/chat/completions"
    body: dict[str, Any] = {
        "model": os.environ["MODEL_NAME"],
        "messages": messages,
        "max_tokens": MAX_TOKENS,
        # NVIDIA's model card for Nemotron 3 Super: temperature 1.0 and top_p 0.95 for all tasks, tool calling
        # included, and avoid greedy decoding. Lower AGENT_TEMPERATURE only if a test shows it helps.
        "temperature": float(os.environ.get("AGENT_TEMPERATURE", "1.0")),
        "top_p": float(os.environ.get("AGENT_TOP_P", "0.95")),
        "seed": seed,
    }
    kwargs: dict[str, Any] = {}
    if os.environ.get("AGENT_FORCE_NONEMPTY", "0") == "1":
        kwargs["force_nonempty_content"] = True  # off by default: with a 4000-token cap it put reasoning into content
    if os.environ.get("AGENT_THINKING") == "0":
        kwargs["enable_thinking"] = False
    if os.environ.get("AGENT_LOW_EFFORT", "1") == "1" and os.environ.get("AGENT_THINKING") != "0":
        kwargs["low_effort"] = True
    budget = os.environ.get("AGENT_REASONING_BUDGET", "1500")
    if budget and os.environ.get("AGENT_THINKING") != "0":
        kwargs["reasoning_budget"] = int(budget)
        body["reasoning_budget"] = int(budget)  # HOUSE-MODEL.md: passed through, effect untested
    if kwargs:
        body["chat_template_kwargs"] = kwargs
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {os.environ['MODEL_TOKEN']}",
        },
    )
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=HTTP["timeout"]) as resp:  # honours HTTP(S)_PROXY from the env
        data = json.loads(resp.read())
    if not data.get("choices"):
        raise ValueError(f"the reply has no choices: {str(data)[:200]}")
    choice = data["choices"][0]
    usage = data.get("usage") or {}
    message = choice.get("message") or {}
    reasoning = message.get("reasoning_content") or message.get("reasoning") or ""
    TRACE["reasoning"] = reasoning
    if reasoning:
        log(f"  reasoning returned separately: {len(reasoning)} chars")
    raw_content = message.get("content") or ""
    if isinstance(raw_content, list):  # content parts: keep the text ones
        raw_content = "".join(str(part.get("text", "")) if isinstance(part, dict) else str(part) for part in raw_content)
    content = re.sub(r"<think>.*?</think>", "", str(raw_content), flags=re.S)
    native: list[dict[str, Any]] = []
    for tc in message.get("tool_calls") or []:
        fn = (tc.get("function") if isinstance(tc, dict) else None) or {}
        if not fn.get("name"):
            continue  # a malformed entry: there is nothing to run
        raw = fn.get("arguments")
        try:
            parsed = json.loads(raw) if isinstance(raw, str) else dict(raw or {})
        except (ValueError, TypeError):
            parsed = {}
        args = {k: (v if isinstance(v, str) else json.dumps(v)) for k, v in parsed.items()}
        native.append({"name": str(fn.get("name", "")), "args": args})
    if os.environ.get("AGENT_DEBUG") == "1":
        log(f"  raw: keys={sorted(message.keys())} native_calls={len(native)} "
            f"head={content[:240]!r} tail={content[-120:]!r}")
    return content, native, str(choice.get("finish_reason")), int(usage.get("completion_tokens") or 0), time.monotonic() - t0


# ---------------------------------------------------------------- tool protocol

def strip_edges(text: str) -> str:
    """Drop one leading and one trailing newline that the call layout adds."""
    if text.startswith("\n"):
        text = text[1:]
    if text.endswith("\n"):
        text = text[:-1]
    return text


def parse_calls(content: str) -> tuple[list[dict[str, Any]], bool]:
    """Parse Qwen3-Coder style calls. Returns (calls, truncated); truncated means a call opened but never closed."""
    calls: list[dict[str, Any]] = []
    end = 0
    for m in CALL_RE.finditer(content):
        args = {k: strip_edges(v) for k, v in PARAM_RE.findall(m.group("body"))}
        calls.append({"name": m.group("name"), "args": args})
        end = m.end()
    return calls, "<function=" in content[end:]


class ToolError(Exception):
    """A failure the model should read and act on; it is returned as the tool result."""


def normalize(call: dict[str, Any]) -> dict[str, Any]:
    """Lowercase the tool name and map parameter aliases to the canonical names."""
    args = {ALIASES.get(k, ALIASES.get(k.lower(), k)): v for k, v in call["args"].items()}
    return {"name": call["name"].strip().lower(), "args": args}


def validate(call: dict[str, Any]) -> str | None:
    """OpenCode's repair for a bad call: the model is told what was wrong as an ordinary tool result."""
    name, args = call["name"], call["args"]
    if name not in TOOL_NAMES:
        return f"Unknown tool: {name}. Available tools: {', '.join(TOOL_NAMES)}."
    spec = next(t for t in TOOL_DEFS if t[0] == name)
    missing = [n for n, _, _, req in spec[2] if req and n not in args]
    if missing:
        return (f"The {name} tool was called with invalid arguments: missing required parameter "
                f"{', '.join(missing)}. Please rewrite the input so it satisfies the expected schema.")
    return None


class Env:
    def __init__(self, task_dir: pathlib.Path, out: pathlib.Path, workdir: pathlib.Path) -> None:
        self.task_dir = task_dir.resolve()
        self.out = out.resolve()
        self.workdir = workdir.resolve()
        self.seen: dict[str, int] = {}  # file -> mtime_ns when the model last read, wrote or edited it
        self.outputs = 0  # long tool outputs saved to disk
        self.output_limit = OUTPUT_CHARS  # tool output beyond this is cut (smaller in the plan style)
        self.good_out = self.workdir / ".good_output"  # the deliverables as the last successful command left them
        self.has_good = False
        self.last_changed = False  # the latest bash command changed the deliverables (so nothing has checked them yet)
        self.clash_cols: set[str] = set()  # input column names that collide with pandas attributes

    def is_grader_path(self, path: pathlib.Path) -> bool:
        try:
            path = path.resolve()
            return self.task_dir in path.parents and (
                path.name in SKIP_NAMES or bool(SKIP_DIRS & set(path.relative_to(self.task_dir).parts)))
        except (OSError, ValueError):
            return False

    def command_blocked(self, cmd: str) -> bool:
        """The plain-text rule, plus shell tricks the regex cannot see: a glob that expands to a grader file, and
        a recursive search or copy of the whole task directory (either would read the checks)."""
        if blocked(cmd):
            return True
        try:
            tokens = shlex.split(cmd)
        except ValueError:
            return False
        roots = {str(self.task_dir).rstrip("/\\"), self.task_dir.as_posix().rstrip("/"), "/input"}
        for tok in tokens:
            if any(ch in tok for ch in "*?["):
                for hit in glob.glob(tok, root_dir=self.workdir)[:5000]:
                    if self.is_grader_path(self.workdir / hit):
                        return True
        whole = any(tok.rstrip("/\\") in roots for tok in tokens)
        if whole and re.search(r"\b(?:rg|ag|ack|rgrep|rsync|tar|zip|7z|xargs)\b|\bfind\b.*(?:-exec|-delete)|"
                               r"\b(?:e|f)?grep\b.*(?:\s-[a-zA-Z]*[rR]|--recursive)|\b(?:cp|mv)\b.*\s-[a-zA-Z]*[rRa]", cmd):
            return True
        return False

    def snapshot_output(self) -> None:
        """Remember the deliverables as they are now (after a command that succeeded)."""
        try:
            if self.good_out.exists():
                shutil.rmtree(self.good_out)
            shutil.copytree(self.out, self.good_out, ignore=shutil.ignore_patterns("reward.json", "pytest_report.json"))
            self.has_good = True
        except OSError:
            pass

    def restore_output(self) -> bool:
        """Put the deliverables back to the last remembered state. False when there is nothing to restore."""
        if not self.has_good:
            return False
        try:
            for item in self.out.iterdir():
                shutil.rmtree(item) if item.is_dir() and not item.is_symlink() else item.unlink()
            shutil.copytree(self.good_out, self.out, dirs_exist_ok=True)
            return True
        except OSError:
            return False

    def resolve(self, raw: str, write: bool) -> pathlib.Path:
        if blocked(raw):
            raise ToolError("Refused: that path is not part of the task inputs.")
        if raw == OUTPUT_ALIAS or raw.startswith(OUTPUT_ALIAS + "/"):
            raw = str(self.out / raw[len(OUTPUT_ALIAS):].lstrip("/"))  # task text writes the output dir as /output
        path = pathlib.Path(raw)
        path = (path if path.is_absolute() else self.workdir / path).resolve()
        roots = [self.workdir, self.out] + ([] if write else [self.task_dir, SKILLS_DIR.resolve()])
        if not any(path == r or r in path.parents for r in roots):
            raise ToolError("Refused: the path is outside the work, output and task directories"
                            + (" (task inputs are read-only)." if write else "."))
        if self.task_dir in path.parents and (path.name in SKIP_NAMES or SKIP_DIRS & set(path.relative_to(self.task_dir).parts)):
            raise ToolError("Refused: that path is not part of the task inputs.")
        return path

    def mark(self, path: pathlib.Path) -> None:
        self.seen[str(path)] = path.stat().st_mtime_ns

    def check_fresh(self, path: pathlib.Path, verb: str) -> None:
        """OpenCode: an existing file must have been read, and not changed since, before it is modified."""
        if not path.exists():
            return
        key = str(path)
        if key not in self.seen:
            raise ToolError(f"You must read file {path} before {verb} it. Use the read tool first.")
        if self.seen[key] != path.stat().st_mtime_ns:
            raise ToolError(f"File {path} has been modified since it was last read. Please read it again before modifying it.")


def cut_output(env: Env, text: str) -> str:
    """Long output keeps its head and tail; the whole text is saved so the model can read the middle."""
    limit = env.output_limit
    if len(text) <= limit:
        return text
    env.outputs += 1
    saved = env.workdir / ".outputs" / f"output-{env.outputs}.txt"
    try:
        saved.parent.mkdir(parents=True, exist_ok=True)
        saved.write_text(text, encoding="utf-8")
        where = f"The full output is saved at {saved}; use read with offset and limit to see the middle."
    except OSError:
        where = ""
    head = OUTPUT_HEAD if limit == OUTPUT_CHARS else limit // 5
    tail = limit - head
    return f"{text[:head]}\n\n...{len(text) - limit} characters elided... {where}\n\n{text[-tail:]}"


def tool_read(env: Env, args: dict[str, str]) -> str:
    path = env.resolve(args["filePath"], write=False)
    if path.is_dir():
        names = sorted(p.name + ("/" if p.is_dir() else "") for p in path.iterdir() if p.name not in SKIP_NAMES | SKIP_DIRS)
        return f"<path>{path}</path>\n<type>directory</type>\n<entries>\n" + "\n".join(names) + f"\n({len(names)} entries)\n</entries>"
    if not path.is_file():
        raise ToolError(f"File not found: {path}")
    if path.suffix.lower() in {".parquet", ".pqt"} and env.task_dir in path.parents:
        return (f"<path>{path}</path>\n<type>file</type>\n<content>\nThis file's schema and first rows are already in the "
                f"first message, under INPUT FILES. Load it in a script with pandas.read_parquet('{path}') to work with "
                "the data.\n</content>")
    if path.suffix.lower() in {".parquet", ".pqt", ".png", ".jpg", ".zip", ".xlsx"}:
        return f"<path>{path}</path>\n<type>file</type>\n<content>\n{preview(path)[:OUTPUT_CHARS]}\n</content>"
    try:
        offset = max(1, int(args.get("offset", "1")))
        limit = max(1, int(args.get("limit", str(READ_LIMIT))))
    except ValueError:
        offset, limit = 1, READ_LIMIT
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    if offset > max(len(lines), 1):
        raise ToolError(f"Offset {offset} is out of range for this file ({len(lines)} lines).")
    shown: list[str] = []
    used = 0
    for i in range(offset - 1, min(len(lines), offset - 1 + limit)):
        line = lines[i] if len(lines[i]) <= READ_LINE_CHARS else lines[i][:READ_LINE_CHARS] + "..."
        if used + len(line) > OUTPUT_CHARS and shown:
            break
        shown.append(f"{i + 1}: {line}")
        used += len(line) + 8
    last = offset - 1 + len(shown)
    env.mark(path)
    more = (f"(Showing lines {offset}-{last} of {len(lines)}. Use offset={last + 1} to continue.)"
            if last < len(lines) else f"(End of file - total {len(lines)} lines)")
    return f"<path>{path}</path>\n<type>file</type>\n<content>\n" + "\n".join(shown) + f"\n\n{more}\n</content>"


def python_error(path: pathlib.Path, text: str) -> str:
    """Syntax error text for a Python file, or '' when it parses (or is not Python)."""
    if path.suffix != ".py":
        return ""
    try:
        ast.parse(text)
    except SyntaxError as exc:
        return f"line {exc.lineno}: {exc.msg}" + (f"\n    {exc.text.strip()}" if exc.text else "")
    return ""


def shell_error(source: str, timeout: float = 10.0) -> str:
    """Syntax error text from `bash -n`, or '' when the script parses."""
    try:
        proc = subprocess.run(["bash", "-n"], input=source, capture_output=True, text=True, timeout=timeout,
                              errors="replace")
    except (OSError, subprocess.TimeoutExpired):
        return ""  # no bash to ask: do not block anything
    return proc.stderr.strip() if proc.returncode else ""


def syntax_problem(path: pathlib.Path, text: str) -> str:
    """Syntax error text for a Python or shell file, or '' when it parses (or is another kind of file)."""
    if path.suffix == ".py":
        return python_error(path, text)
    if path.suffix in (".sh", ".bash"):
        return shell_error(text)
    return ""


# ---- diagnostics after a change, in the style of OpenCode's language-server errors: errors only, capped.
# Python gets undefined-name detection (a NameError waiting to happen); there is no linter in the sandbox image.

MODULE_IMPLICIT = {"__file__", "__name__", "__doc__", "__builtins__", "__spec__", "__loader__", "__package__",
                   "__path__", "__annotations__", "__class__"}
MAX_DIAGNOSTICS = 20


def undefined_names(source: str) -> list[tuple[int, str]]:
    """Names that code reads but nothing in the file (or builtins) defines. Empty when the file does not parse,
    when it uses `import *`, or when every name resolves."""
    try:
        tree = ast.parse(source)
        top = symtable.symtable(source, "<check>", "exec")
    except (SyntaxError, ValueError):
        return []
    for n in ast.walk(tree):
        if isinstance(n, ast.ImportFrom) and any(a.name == "*" for a in n.names):
            return []
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in {"globals", "exec", "eval"}:
            return []  # names may be defined dynamically: stay silent rather than guess
    tables: list[symtable.SymbolTable] = []

    def walk(table: symtable.SymbolTable) -> None:
        tables.append(table)
        for child in table.get_children():
            walk(child)

    walk(top)
    defined = set(dir(builtins)) | MODULE_IMPLICIT
    for sym in top.get_symbols():
        if sym.is_assigned() or sym.is_imported() or sym.is_namespace():
            defined.add(sym.get_name())
    for table in tables[1:]:  # a `global x` inside a function that assigns x defines it for the module
        for sym in table.get_symbols():
            if sym.is_declared_global() and sym.is_assigned():
                defined.add(sym.get_name())
    missing: set[str] = set()
    for table in tables:
        for sym in table.get_symbols():
            if not sym.is_referenced() or sym.get_name() in defined:
                continue
            if table is top or sym.is_global():
                missing.add(sym.get_name())
    found = []
    for name in sorted(missing):
        lines = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Name) and n.id == name and isinstance(n.ctx, ast.Load)]
        found.append((min(lines) if lines else 1, name))
    return sorted(found)


def diagnostics(path: pathlib.Path, text: str) -> str:
    """OpenCode-style block for the model: errors found in the file's text, or '' when there are none."""
    lines: list[str] = []
    if path.suffix == ".py":
        problem = python_error(path, text)
        if problem:
            lines.append(f"ERROR {problem.splitlines()[0]}")
        else:
            lines += [f"ERROR [line {n}] undefined name '{name}'" for n, name in undefined_names(text)]
    elif path.suffix in (".sh", ".bash"):
        problem = shell_error(text)
        if problem:
            lines.append(f"ERROR {problem.splitlines()[0]}")
    if not lines:
        return ""
    more = f"\n... and {len(lines) - MAX_DIAGNOSTICS} more" if len(lines) > MAX_DIAGNOSTICS else ""
    return f'\n\nCode problems found in this file, please fix:\n<diagnostics file="{path}">\n' + "\n".join(lines[:MAX_DIAGNOSTICS]) + more + "\n</diagnostics>"


def output_problems(out: pathlib.Path) -> list[str]:
    """Deliverables that are unreadable or hold NaN/infinity. Silent when everything parses and is finite."""
    msgs: list[str] = []
    for path in sorted(out.rglob("*")):
        if not path.is_file() or path.name in {"reward.json", "pytest_report.json"}:
            continue
        try:
            if path.suffix == ".json":
                bad: list[str] = []
                json.loads(path.read_text(encoding="utf-8"), parse_constant=bad.append)
                if bad:
                    msgs.append(f"{path.name}: contains {', '.join(sorted(set(bad)))} (not valid JSON; write the value the maths gives or the task states)")
            elif path.suffix == ".csv":
                with path.open(newline="", encoding="utf-8", errors="replace") as fh:
                    rows = list(csv.reader(fh))
                widths = {len(r) for r in rows if r}
                if len(widths) > 1:
                    msgs.append(f"{path.name}: rows have different numbers of fields ({sorted(widths)})")
                cells = sum(1 for r in rows[1:] for c in r if c.strip().lower() in {"nan", "inf", "-inf", "+inf", "infinity"})
                if cells:
                    msgs.append(f"{path.name}: {cells} cells are NaN or infinite (fine only if the task asks for missing values)")
            elif path.suffix in {".parquet", ".pqt"}:
                import pandas as pd

                df = pd.read_parquet(path)
                num = df.select_dtypes("number")
                nonfinite = int(num.isna().sum().sum() + (num.abs() == float("inf")).sum().sum())
                if nonfinite:
                    msgs.append(f"{path.name}: {nonfinite} values are NaN or infinite (fine only if the task asks for missing values)")
        except Exception as exc:  # csv.Error, pyarrow errors, OSError, ...
            msgs.append(f"{path.name}: cannot be read ({type(exc).__name__}: {str(exc)[:100]})")
    return msgs[:5]


def out_state(env: Env) -> dict[str, int]:
    return {str(p): p.stat().st_mtime_ns for p in env.out.rglob("*") if p.is_file()}


def script_state(env: Env) -> dict[str, int]:
    """Modification times of the Python and shell scripts in the work directory (skipping saved tool output)."""
    return {str(p): p.stat().st_mtime_ns for pattern in ("*.py", "*.sh") for p in env.workdir.rglob(pattern)
            if ".outputs" not in p.parts}


def tool_write(env: Env, args: dict[str, str]) -> str:
    path = env.resolve(args["filePath"], write=True)
    env.check_fresh(path, "overwriting")
    content = args["content"]
    problem = syntax_problem(path, content)
    if problem:
        raise ToolError(f"Not written: the code has a syntax error ({problem}). Fix it and call write again; "
                        "if your reply was long, write a shorter file.")
    existed = path.exists()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content if content.endswith("\n") else content + "\n", encoding="utf-8")
    env.mark(path)
    snapshot(path)
    if env.out in path.parents:
        env.snapshot_output()
    return f"{'Overwrote' if existed else 'Wrote'} {path} ({len(content.splitlines())} lines)." + diagnostics(path, content)


# ---- edit: OpenCode's replacer chain. Each replacer yields candidate substrings of `content` that may be what the
# model meant by `find`; the first candidate that occurs exactly once (or any, with replaceAll) is replaced.

def _block_at(lines: list[str], i: int, n: int) -> str:
    return "\n".join(lines[i:i + n])


def simple_replacer(content: str, find: str) -> Iterator[str]:
    yield find


def line_trimmed_replacer(content: str, find: str) -> Iterator[str]:
    lines, want = content.split("\n"), find.split("\n")
    if want and want[-1] == "":
        want.pop()
    for i in range(len(lines) - len(want) + 1):
        if all(lines[i + j].strip() == want[j].strip() for j in range(len(want))):
            yield _block_at(lines, i, len(want))


def block_anchor_replacer(content: str, find: str) -> Iterator[str]:
    lines, want = content.split("\n"), find.split("\n")
    if want and want[-1] == "":
        want.pop()
    if len(want) < 3:
        return
    first, last = want[0].strip(), want[-1].strip()
    spans = []  # (opener, nearest closer) for every line matching the first anchor
    for i in range(len(lines)):
        if lines[i].strip() == first:
            closer = next((j for j in range(i + 2, len(lines)) if lines[j].strip() == last), None)
            if closer is not None:
                spans.append((i, closer))
    if not spans:
        return

    def score(span: tuple[int, int]) -> float:
        i, j = span
        mid_have, mid_want = lines[i + 1:j], want[1:-1]
        if not mid_want or not mid_have:
            return 1.0
        return difflib.SequenceMatcher(None, "\n".join(x.strip() for x in mid_have), "\n".join(x.strip() for x in mid_want)).ratio()

    best = spans[0] if len(spans) == 1 else max(spans, key=score)
    if len(spans) > 1 and score(best) < 0.3:
        return
    yield _block_at(lines, best[0], best[1] - best[0] + 1)


def whitespace_normalized_replacer(content: str, find: str) -> Iterator[str]:
    def norm(s: str) -> str:
        return re.sub(r"\s+", " ", s).strip()

    lines, want = content.split("\n"), find.split("\n")
    if want and want[-1] == "":
        want.pop()
    target = norm("\n".join(want))
    for i in range(len(lines) - len(want) + 1):
        if norm(_block_at(lines, i, len(want))) == target:
            yield _block_at(lines, i, len(want))


def indentation_flexible_replacer(content: str, find: str) -> Iterator[str]:
    def dedent(block: list[str]) -> str:
        indents = [len(x) - len(x.lstrip()) for x in block if x.strip()]
        cut = min(indents) if indents else 0
        return "\n".join(x[cut:] if x.strip() else x for x in block)

    lines, want = content.split("\n"), find.split("\n")
    if want and want[-1] == "":
        want.pop()
    target = dedent(want)
    for i in range(len(lines) - len(want) + 1):
        if dedent(lines[i:i + len(want)]) == target:
            yield _block_at(lines, i, len(want))


def trimmed_boundary_replacer(content: str, find: str) -> Iterator[str]:
    trimmed = find.strip()
    if trimmed and trimmed != find and trimmed in content:
        yield trimmed


REPLACERS = [simple_replacer, line_trimmed_replacer, block_anchor_replacer, whitespace_normalized_replacer,
             indentation_flexible_replacer, trimmed_boundary_replacer]


def replace_text(content: str, old: str, new: str, replace_all: bool) -> str:
    if old == new:
        raise ToolError("No changes to apply: oldString and newString are identical.")
    if not old.strip():
        raise ToolError("oldString is empty. To create or replace a whole file, use write.")
    found = False
    for replacer in REPLACERS:
        for search in replacer(content, old):
            if replacer is not simple_replacer and len(search) > 3 * len(old) + 200:
                continue  # a fuzzy match far larger than what the model wrote is probably a different block
            idx = content.find(search)
            if idx == -1:
                continue
            found = True
            if replace_all:
                return content.replace(search, new)
            if idx != content.rfind(search):
                continue
            return content[:idx] + new + content[idx + len(search):]
    if not found:
        raise ToolError("Could not find oldString in the file. It must match exactly, including whitespace, "
                        "indentation, and line endings. Read the file again and copy the text.")
    raise ToolError("Found multiple matches for oldString. Provide more surrounding context to make the match "
                    "unique, or set replaceAll to change every occurrence.")


def tool_edit(env: Env, args: dict[str, str]) -> str:
    path = env.resolve(args["filePath"], write=True)
    if not path.is_file():
        raise ToolError(f"File not found: {path}. Use write to create it.")
    env.check_fresh(path, "editing")
    try:
        before = path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        raise ToolError(f"{path.name} is not UTF-8 text, so it cannot be edited here. Write a new file instead.")
    flag = str(args.get("replaceAll", "false")).strip().lower() in {"true", "1", "yes"}
    updated = replace_text(before, args["oldString"], args["newString"], flag)
    problem = syntax_problem(path, updated)
    if problem and not syntax_problem(path, before):
        raise ToolError(f"Not applied: the edit would leave a syntax error ({problem}). The file is unchanged; "
                        "fix the replacement and call edit again.")
    path.write_text(updated, encoding="utf-8")
    env.mark(path)
    snapshot(path)
    return "Edit applied successfully." + diagnostics(path, updated)


def run_shell(cmd: str, cwd: pathlib.Path, env: dict[str, str], timeout: float) -> tuple[int, str, bool]:
    """Run a command in its own process group with stdin closed. On a timeout the whole group is killed, so nothing
    keeps running (or writing to the output directory) after the model has been told it was stopped."""
    kwargs: dict[str, Any] = {"start_new_session": True} if os.name == "posix" else {}
    proc = subprocess.Popen(["bash", "-c", cmd], cwd=cwd, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, **kwargs)
    try:
        out, _ = proc.communicate(timeout=timeout)
        return proc.returncode, out.decode("utf-8", errors="replace"), False
    except subprocess.TimeoutExpired:
        try:
            if os.name == "posix":
                os.killpg(proc.pid, signal.SIGKILL)
            else:
                proc.kill()
        except OSError:
            pass
        try:
            proc.communicate(timeout=5)
        except Exception:
            pass
        return -9, "", True


def tool_bash(env: Env, args: dict[str, str], remaining: float) -> str:
    cmd = args["command"].strip()
    if env.command_blocked(cmd):
        raise ToolError("Refused: that command would read files that are not part of the task inputs. Name the "
                        "specific input files or folders (for example environment/data) instead of the whole task directory.")
    try:
        timeout = float(args.get("timeout", "120"))
    except ValueError:
        timeout = 120.0
    timeout = max(10.0, min(timeout, 600.0, remaining - 30))
    problem = shell_error(cmd)
    if problem:
        return f"Not run: the command has a shell syntax error.\n{problem}\nFix the quoting and call bash again."
    run_env = dict(os.environ, OUT=str(env.out), PYTHONPATH=str(env.workdir), PYTHONDONTWRITEBYTECODE="1")
    scripts_before = script_state(env)
    out_before = out_state(env)
    returncode, output, timed_out = run_shell(cmd, env.workdir, run_env, timeout)
    changed = out_state(env) != out_before
    env.last_changed = changed
    restored = False
    if changed and (timed_out or returncode):
        restored = env.restore_output()  # a command that fails must not leave a broken deliverable behind
    elif changed:
        env.snapshot_output()
    restore_note = ("\n\nNOTE: this command failed after changing the deliverables, so they were put back to the state "
                    "your last successful command left. Fix the failure and run again.") if restored else ""
    if timed_out:
        return (f"Command timed out after {timeout:.0f}s and was stopped. The code is too slow: time it on one "
                "case, vectorize across cases, use fewer grid points or an implicit/banded scheme. Do not rerun "
                "it unchanged." + restore_note)
    text = output.strip() or "(no output)"
    if returncode:
        text += f"\n\n[exit code {returncode}]"
        text += clash_hint(env, cmd, text)
        if inline_only_trace(text):
            text += ("\nHint: this code ran inline, so the traceback shows no source line. Save it to a file in the work "
                     "directory with write and run the file: then the error shows the failing line, and you can read "
                     "the file with offset and limit.")
    for path, stamp in script_state(env).items():  # scripts this command created or changed (cat > f.py <<EOF, sed -i)
        if scripts_before.get(path) != stamp:
            try:
                text += diagnostics(pathlib.Path(path), pathlib.Path(path).read_text(encoding="utf-8", errors="replace"))
            except OSError:
                pass
    text += restore_note
    if changed and not restored:
        problems = output_problems(env.out)
        if problems:
            text += "\n\nOutput check (the deliverables just changed):\n" + "\n".join(f"- {m}" for m in problems)
    return text


def run_call(env: Env, call: dict[str, Any], remaining: float) -> str:
    """Run one normalized call. Every failure comes back as text for the model, never as an exception."""
    problem = validate(call)
    if problem:
        return problem
    name, args = call["name"], call["args"]
    try:
        if name == "read":
            out = tool_read(env, args)
        elif name == "write":
            out = tool_write(env, args)
        elif name == "edit":
            out = tool_edit(env, args)
        else:
            out = tool_bash(env, args, remaining)
    except ToolError as exc:
        out = str(exc)
    except OSError as exc:
        out = f"{type(exc).__name__}: {exc}"
    except Exception as exc:  # a bug or odd input in a tool must cost one request, not the run
        log(f"internal error in {name}: {type(exc).__name__}: {exc}")
        out = f"The {name} tool failed ({type(exc).__name__}: {str(exc)[:200]}). Try a different approach."
    if name == "bash":
        out = hide_check_files(out)
    return cut_output(env, scrub(out)) if name != "read" else scrub(out)


# ---------------------------------------------------------------- request view

def request_view(messages: list[dict[str, Any]], result_idx: list[int]) -> list[dict[str, Any]]:
    """The messages as sent: older long tool results are shortened (the stored history stays whole)."""
    old = set(result_idx[:-KEEP_FULL_RESULTS]) if len(result_idx) > KEEP_FULL_RESULTS else set()
    view = []
    for i, m in enumerate(messages):
        text = m["content"]
        if i in old and len(text) > TRIM_OVER:
            text = text[:TRIM_KEEP] + f"\n...[older tool output shortened: {len(text) - TRIM_KEEP} characters left out]"
        view.append({"role": m["role"], "content": text})
    return view


LAST_STEP = (
    "This is your last request. If your last check passed, do not change the deliverables now: reply with one short "
    "message. Change them only to fix a failure your last check showed, and only if you also run the fix in this same "
    "reply. After this reply the run ends and nothing more can be changed."
)


DONE_WORDS_RE = re.compile(r"\b(complete|completed|done|finished|ready|success|successful|successfully)\b", re.I)
SHELL_CHAIN_RE = re.compile(r"&&|\|\||;|\||`|\$\(|>|<")  # anything beyond printing a message


def is_done_signal(command: str) -> bool:
    """A command that only prints a short completion message (echo 'Task complete'): Nemotron's way of saying it
    is finished, since it has no other tool for a final message. A trailing `&& exit 0` is allowed."""
    cmd = re.sub(r"\s*&&\s*exit\s+0\s*$", "", command.strip())
    m = re.match(r"^(?:echo|printf)\s+(.+)$", cmd, re.S)
    if not m or len(m.group(1)) > 120:
        return False
    msg = m.group(1).strip()
    if len(msg) >= 2 and msg[0] == msg[-1] and msg[0] in "'\"" and msg[0] not in msg[1:-1]:
        msg = msg[1:-1]  # one quoted string may hold any characters
    elif SHELL_CHAIN_RE.search(msg):
        return False
    return bool(DONE_WORDS_RE.search(msg)) and "\n" not in msg


def finish_note(env: Env) -> str | None:
    """A model that stops with nothing in the output directory has not delivered anything."""
    if any(p.is_file() for p in env.out.rglob("*")):
        return None
    return ("The output directory is still empty, so nothing is delivered. Write the deliverables the task asks "
            f"for into {env.out}, run them, then stop.")


# ---------------------------------------------------------------- main loop

def alias_output_dir(out: pathlib.Path, link: str = OUTPUT_ALIAS) -> None:
    """Task texts often say `/output/...`, but the scoring run mounts only /app/output. Make /output lead to the real
    output directory when nothing is mounted there, so a script that writes to /output still delivers."""
    try:
        if not os.path.lexists(link):
            os.symlink(str(out.resolve()), link)
    except OSError:
        pass  # not root, read-only root filesystem, or Windows: the tools still map /output for the model


def sweep_output(out: pathlib.Path) -> int:
    """Last line of defence: no canary GUID may appear in a deliverable. Any that does is blanked in place (same
    length, so structured files stay readable). Returns how many files were changed."""
    patterns = [re.compile(re.escape(g.encode("utf-8")), re.I) for g in CANARY_GUIDS]
    changed = 0
    for path in sorted(out.rglob("*")) if patterns else []:
        if not path.is_file():
            continue
        try:
            data = path.read_bytes()
            new = data
            for pattern in patterns:
                new = pattern.sub(lambda m: b"0" * len(m.group(0)), new)
            if new != data:
                path.write_bytes(new)
                changed += 1
                log(f"canary found in {path.name}: blanked")
        except OSError:
            continue
    return changed


def solve(task_dir_arg: str, out_arg: str) -> int:
    try:
        return _solve(task_dir_arg, out_arg)
    finally:  # whatever way the run ended, no deliverable may carry the canary
        try:
            load_canary(pathlib.Path(task_dir_arg))
            sweep_output(pathlib.Path(out_arg))
        except Exception as exc:
            log(f"canary sweep failed: {type(exc).__name__}: {exc}")


def _solve(task_dir_arg: str, out_arg: str) -> int:
    task_dir = pathlib.Path(task_dir_arg)
    out = pathlib.Path(out_arg)
    out.mkdir(parents=True, exist_ok=True)
    alias_output_dir(out)
    workdir = pathlib.Path(os.environ.get("AGENT_WORKDIR", "/tmp/t1_work"))
    workdir.mkdir(parents=True, exist_ok=True)

    missing = [k for k in ("MODEL_ENDPOINT", "MODEL_TOKEN", "MODEL_NAME") if not os.environ.get(k)]
    if missing:
        log(f"missing environment: {', '.join(missing)}; no model call made")
        return 0

    start = time.monotonic()
    limit = min(card_timeout(task_dir) - SAFETY_MARGIN_SEC, HARD_UNIT_SEC)
    seed = int(os.environ.get("QFBENCH_SEED", "0") or 0)
    log(f"thinking={'off' if os.environ.get('AGENT_THINKING') == '0' else 'default'}")

    trace_init()
    load_canary(task_dir)
    instruction = scrub((task_dir / "instruction.md").read_text(encoding="utf-8"))
    notes, used = load_skills(instruction)
    notes_block = f"\n\nSKILLS (general method guidance, not task data):\n{notes}" if notes else ""
    log(f"skills: {', '.join(used) or 'none'} ({len(notes)} chars)")
    env = Env(task_dir, out, workdir)
    env.clash_cols = input_clash_columns(task_dir)
    plan = os.environ.get("AGENT_STYLE", "default") == "plan"
    if plan:
        env.output_limit = OUTPUT_CHARS_PLAN
    log(f"style: {'plan' if plan else 'default'}")
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": (SYSTEM_PLAN if plan else SYSTEM) + environment_note() + notes_block},
        {
            "role": "user",
            "content": (
                f"TASK SPECIFICATION:\n{instruction}\n\n"
                f"INPUT FILES under {task_dir} (previews):\n{describe_inputs(task_dir)}\n\n"
                f"Work directory: {workdir}\nOutput directory for deliverables: {out} (the task text may write it as "
                f"{OUTPUT_ALIAS}: that is this same directory)"
            ),
        },
    ]
    result_idx: list[int] = []  # indexes of the user messages that carry tool results
    recent: list[str] = []  # canonical text of the latest calls, for the repeat guard
    empty_finishes = 0

    trace("start", task=task_dir.name, skills=used, thinking=os.environ.get("AGENT_THINKING", "default"),
          temperature=os.environ.get("AGENT_TEMPERATURE", "1.0"),
          reasoning_budget=os.environ.get("AGENT_REASONING_BUDGET", "1500"))
    for call in range(1, MAX_CALLS + 1):
        TRACE["call"] = call
        remaining = limit - (time.monotonic() - start)
        if remaining < 60:
            log("out of time budget")
            trace_end(messages, "out of time budget")
            return 0
        trace("request", last_user=messages[-1]["content"], messages=len(messages))
        HTTP["timeout"] = max(20.0, min(300.0, remaining - 5))
        try:
            content, native, finish, tokens, secs = chat(request_view(messages, result_idx), seed)
        except Exception as exc:  # network, HTTP, malformed reply: the slot is charged, the run goes on
            log(f"call {call} failed: {type(exc).__name__}: {exc}")  # the slot is charged; no silent retry
            time.sleep(3)
            continue
        trace("reply", secs=round(secs, 1), tokens=tokens, finish=finish, content=content,
              reasoning=TRACE.get("reasoning", ""), server_parsed_calls=native)
        text_calls, truncated = parse_calls(content)
        calls = [normalize(c) for c in native + text_calls]  # the server may have parsed them; otherwise they are in the text
        log(f"call {call}: {secs:.0f}s, {tokens} tokens, finish={finish}, calls={[c['name'] for c in calls]}"
            f"{' (server-parsed)' if native else ''}{' TRUNCATED' if truncated else ''}")
        history = content + ("\n" + "\n".join(render_call(c) for c in native) if native else "")
        messages.append({"role": "assistant", "content": history.strip() or "(no output)"})

        results: list[str] = []
        last_failed = False  # the latest call in this reply ended with a failure or a timeout
        for c in calls:
            if plan and c["name"] == "finish":
                note = finish_note(env)
                trace("tool", name="finish", args=c["args"], result=note or "(run ended)", secs=0)
                if note is None:
                    log("  finish called: finished")
                    trace_end(messages, "finished (finish tool)")
                    return 0
                results.append(f"[finish]\n{note}")
                continue
            if c["name"] == "bash" and is_done_signal(c["args"].get("command", "")) and finish_note(env) is None:
                trace("tool", name="bash", args=c["args"], result="(completion message: run ended)", secs=0)
                log("  completion message in an echo command: finished")
                trace_end(messages, "finished (completion message)")
                return 0
            t_tool = time.monotonic()
            key = c["name"] + json.dumps(c["args"], sort_keys=True)
            if len(recent) >= DOOM_REPEATS - 1 and all(r == key for r in recent[-(DOOM_REPEATS - 1):]):
                res = (f"You have made the same {c['name']} call {DOOM_REPEATS} times in a row with identical "
                       "arguments and the same result. Do something different: change the code, or stop if the task is done.")
            else:
                res = run_call(env, c, remaining)
            recent.append(key)
            last_failed = "[exit code" in res or "timed out" in res or validate(c) is not None
            trace("tool", name=c["name"], args=c["args"], result=res, secs=round(time.monotonic() - t_tool, 1))
            label = " ".join(x for x in (c["name"], c["args"].get("filePath", "")) if x)
            log(f"  {label} -> {res[:70]!r}")
            results.append(f"[{label}]\n{res}")
            if c["name"] == "bash" and is_done_signal(c["args"].get("command", "")):
                results.append(finish_note(env) or "")  # a completion message with nothing delivered is not an ending
        if truncated:
            results.append(
                "NOTE: your reply was cut off at the output limit and the last call was lost. Write smaller "
                "files (about 100 lines, short comments, no derivations in comments) and fewer calls per reply."
            )
        elif finish == "length" and not calls:
            results.append(
                "NOTE: you ran out of output tokens while reasoning, before any function call. Reason in at most "
                "a few sentences, then emit the function call right away."
            )
        if not calls and not truncated and finish != "length":
            note = finish_note(env)  # a reply without a function call ends the run, as in OpenCode
            if note is None or empty_finishes >= MAX_EMPTY_FINISHES:
                log("no function call: finished")
                trace_end(messages, "finished")
                return 0
            empty_finishes += 1
            results.append(note)
        body = "\n\n".join(f"<tool_response>\n{r}\n</tool_response>" for r in results) or "(no output)"
        elapsed = time.monotonic() - start
        clock = f"elapsed {int(elapsed) // 60}m{int(elapsed) % 60:02d}s"
        body += (f"\n\n[steps left: {MAX_CALLS - call}, {clock}]" if plan
                 else f"\n\n[requests used: {call} of {MAX_CALLS}, {clock}]")
        if elapsed >= SOFT_TARGET_SEC:
            body += " Time is short: finish what is needed and stop."
        elif (calls and calls[-1]["name"] == "bash" and not last_failed and not env.last_changed
              and any(p.is_file() for p in env.out.rglob("*"))):
            body += (" The deliverables are saved and your last command succeeded. If your checks against the task "
                     + ("pass, call finish now." if plan else "pass, finish now: reply with one short message and no function call."))
        if call == MAX_CALLS - 1:
            body += "\n\n" + LAST_STEP
        messages.append({"role": "user", "content": body})
        result_idx.append(len(messages) - 1)
    log("request budget used; leaving whatever was written")
    trace_end(messages, "request budget used")
    return 0  # exit 0: a wrong or missing answer is scored as such, it is not a crash


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Track 1 agent")
    parser.add_argument("verb", choices=["solve"])
    parser.add_argument("--task-dir", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    try:
        return solve(args.task_dir, args.out)
    except Exception as exc:  # whatever was written to the output directory is still scored
        import traceback

        log(f"unexpected error, stopping: {type(exc).__name__}: {exc}")
        traceback.print_exc(file=sys.stderr)
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
