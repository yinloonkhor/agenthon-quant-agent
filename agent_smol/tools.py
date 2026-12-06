"""File and script tools behind the model's native tool calls (agent version 05, tool calling).

- write_file / append_file: write a new file or append a section. Refused: the grader's files (checks/, card.toml,
  manifest.json), a .py name that would shadow a Python module, and content over MAX_WRITE_CHARS (4_5, as 4_3: an
  existing script may be overwritten).
- edit_file: targeted replacement (exact match, then a forgiving match, then a block-anchor match), refused if the
  edit would break a .py file's syntax; returns the edited region, numbered.
- run_file(path): runs a script once in real Python and returns what it printed. If the script fails, it raises with
  the traceback (file, line and source; runs of library frames collapsed so the script's own lines survive any cut;
  5_4: a long exception message cut to about 300 characters after a FAILED AT line naming the script's failing line,
  and a note when the same error at the same line comes back after an edit).
  A script that runs past the time limit is stopped together with any processes it started.
- read_file: numbered lines of a text file.
- search_file (4_1): the numbered lines that contain a text, with a few lines around each.
- open (for the python notebook, version 3_8): the real open(), refusing the grader's files and module-shadowing
  script names.
Every function raises on failure; the agent loop turns the exception's message into the tool result.
"""
from __future__ import annotations

import hashlib
import json
import os
import pathlib
import re
import signal
import subprocess


def no_core_dump() -> None:
    """7_10: runs in a script's child process before exec: no core dump when it is stopped with SIGABRT."""
    try:
        import resource

        resource.setrlimit(resource.RLIMIT_CORE, (1, 1))
    except (ImportError, ValueError, OSError):
        pass
import sys
import unicodedata
from typing import Any, Callable

GRADER_NAMES = {"card.toml", "manifest.json"}
GRADER_DIRS = {"checks"}
RESULT_LIMIT = 6000  # characters of script output returned; the step observation is cut further by the agent
RUNNER = pathlib.Path(__file__).resolve().parent / "t1_runner.py"  # 4_14: runs scripts and keeps their variables
STATE_DIR = ".t1_state"  # in the work directory, one folder per script


def state_dir(workdir: pathlib.Path, script: pathlib.Path) -> pathlib.Path:
    return workdir / STATE_DIR / script.stem


def kept_state(workdir: pathlib.Path, script: pathlib.Path) -> dict | None:
    """4_14: what the last successful run of a script left (state.json: ran_chars, ran_sha, vars, skipped), or None."""
    try:
        return json.loads((state_dir(workdir, script) / "state.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


class ScriptFailed(RuntimeError):
    """A script run by run_file exited with an error; the message holds its output and traceback."""


class Refused(ValueError):
    """A write the rules forbid (a module-shadowing script name); nothing was changed."""


FRAME = re.compile(r'^\s*File "([^"]+)", line \d+, in ')
HARMLESS_NAMES = {"test", "tests", "this", "antigravity", "idlelib", "turtledemo"}  # stdlib names nothing here imports


def module_names() -> set[str]:
    """Top-level names a script file must not take: the standard library and every installed package. A script's
    own folder comes first on Python's import path, so inspect.py there replaces the real inspect for numpy too."""
    import importlib.metadata

    names = set(sys.stdlib_module_names)
    try:
        names |= set(importlib.metadata.packages_distributions())
    except Exception:
        pass
    names |= {"numpy", "pandas", "scipy", "statsmodels", "sklearn", "arch", "pyarrow", "helpers"}
    return names - HARMLESS_NAMES


def shadow_message(path: pathlib.Path) -> str:
    return (f"{path.name} would hide Python's own module '{path.stem}' from every script in {path.parent} (numpy and "
            f"pandas import it), so imports break. Use another name, for example {path.stem}_task.py.")


QUOTES = str.maketrans({"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"', "\u2013": "-", "\u2014": "-",
                        "\u00a0": " ", "\u2009": " ", "\u202f": " "})


def loosen(text: str) -> str:
    """The forgiving form edit_file falls back to: NFKC Unicode, ASCII quotes and dashes, no trailing spaces."""
    text = unicodedata.normalize("NFKC", text).translate(QUOTES)
    return "\n".join(line.rstrip() for line in text.split("\n"))


def anchored_block(text: str, old: str, min_similarity: float = 0.6) -> tuple[int, int, float] | None:
    """OpenCode's block-anchor match: the one block of the file whose first and last lines equal the old text's
    (ignoring surrounding spaces), about as long, with the lines between at least min_similarity alike. Returns
    (first, last, similarity) as 0-based line numbers, or None. Super once edited from memory of an older version:
    its first and last lines matched, one line between did not."""
    import difflib

    olds = [line.strip() for line in old.strip("\n").split("\n")]
    if len(olds) < 3:
        return None
    lines = text.split("\n")
    stripped = [line.strip() for line in lines]
    found = []
    for first, line in enumerate(stripped):
        if line != olds[0]:
            continue
        for last in range(first + 2, min(len(lines), first + len(olds) + 3)):
            if stripped[last] == olds[-1] and abs((last - first + 1) - len(olds)) <= 2:
                middle = difflib.SequenceMatcher(None, "\n".join(stripped[first + 1:last]),
                                                 "\n".join(olds[1:-1])).ratio()
                if middle >= min_similarity:
                    found.append((first, last, middle))
                break
    return found[0] if len(found) == 1 else None


def same_lines_block(text: str, old: str) -> tuple[int, int] | None:
    """4_9: the one block of the file whose lines equal the old text's lines apart from leading and trailing spaces,
    as 0-based (first, last), or None. In train traces most refused edits had the right lines at a drifted indent."""
    olds = [line.strip() for line in old.strip("\n").split("\n")]
    if not any(olds):
        return None
    stripped = [line.strip() for line in text.split("\n")]
    n = len(olds)
    hits = [i for i in range(len(stripped) - n + 1) if stripped[i:i + n] == olds]
    return (hits[0], hits[0] + n - 1) if len(hits) == 1 else None


def reindent(new: str, old: str, file_first_line: str) -> str:
    """4_9: new text shifted by the indent difference between the file's matched first line and the old text's first
    line, so an edit sent at a drifted indent lands at the file's indent (blank lines are left alone)."""
    first_old = next((line for line in old.strip("\n").split("\n") if line.strip()), "")
    delta = (len(file_first_line) - len(file_first_line.lstrip())) - (len(first_old) - len(first_old.lstrip()))
    if delta == 0:
        return new
    out = []
    for line in new.split("\n"):
        if not line.strip():
            out.append(line)
        elif delta > 0:
            out.append(" " * delta + line)
        else:
            cut = min(-delta, len(line) - len(line.lstrip(" ")))
            out.append(line[cut:])
    return "\n".join(out)


# 7_21c: in r76-r87, 46 edits were refused for breaking the script's indentation ("unexpected indent"), and in 54 of
# the 61 such refusals found in the traces the old and new text had their first line less indented than the lines after
# it (old "# Map CIK\n  cik_to_manager = ..." for the file's "# Map CIK\ncik_to_manager = ..."): reindent shifts every
# line by the first line's offset, so the 2 extra spaces stayed and the edit was refused, and 13f then read its script 4
# times and was refused 4 times. When that shift breaks a script that parsed, the first line and the lines after it are
# shifted by their own offsets instead, as long as the lines after the first share one offset.
SPLIT_SHIFT_MARK = "the first line and the lines after it shifted separately"


def shift_line(line: str, delta: int) -> str:
    """line moved right by delta spaces (left by -delta, never past its own indent); blank lines stay as they are."""
    if not line.strip() or delta == 0:
        return line
    if delta > 0:
        return " " * delta + line
    return line[min(-delta, len(line) - len(line.lstrip(" "))):]


def reindent_split(new: str, old: str, file_lines: list[str]) -> str | None:
    """7_21c: new text with its first non-blank line shifted by the first line's indent offset (file minus old) and
    the rest by the offset the old text's later lines share; None when the old text has fewer than 2 non-blank lines,
    its later lines do not share one offset, or that offset equals the first line's (then reindent does the job)."""
    olds = old.strip("\n").split("\n")
    if len(olds) != len(file_lines):
        return None

    def indent(s: str) -> int:
        return len(s) - len(s.lstrip(" "))

    deltas = [indent(f) - indent(o) for o, f in zip(olds, file_lines) if o.strip()]
    if len(deltas) < 2 or len(set(deltas[1:])) != 1 or deltas[1] == deltas[0]:
        return None
    out, seen = [], False
    for line in new.split("\n"):
        out.append(shift_line(line, deltas[1] if seen else deltas[0]))
        seen = seen or bool(line.strip())
    return "\n".join(out)


def closest_region(text: str, old: str) -> str:
    """For a failed edit: the file's lines that best match the old text's first line, numbered, to copy exactly."""
    import difflib

    olds = [line.strip() for line in old.strip("\n").split("\n") if line.strip()]
    if not olds:
        return ""
    lines = text.split("\n")
    scores = [difflib.SequenceMatcher(None, line.strip(), olds[0]).ratio() for line in lines]
    best = max(range(len(lines)), key=scores.__getitem__) if lines else 0
    if not lines or scores[best] < 0.5:
        return " Read the lines around it first with read_file."
    start, end = max(0, best - 2), min(len(lines), best + len(olds) + 3)
    shown = "\n".join(f"{n + 1:4d}: {lines[n]}" for n in range(start, end))
    return f" The closest region is lines {start + 1}-{end}; copy the old text from it exactly:\n{shown}"


READ_LIMIT = 400  # most lines read_file returns at once
SEARCH_MATCHES = 30  # most matches search_file shows
LAST_LINE_CHARS = 150  # a script's last line, as shown in the refusal and the cut note
# 7_11a: a read of part of a .py script is widened to whole top-level statements. In r69-r75, 293 reads of the model's
# own script in 104 failing runs (45 in 51 passing): 162 asked for 40 lines or fewer and 123 came right after another
# read of the same script ("let's see where the loop ends", "read a bit more": 13f paged back 160 -> 140 -> 100 -> 80 ->
# 60 in five requests; mc-greek read lines 677, 677, 677, 676 for one exact old text). The window is moved out to the
# start of the top-level statement it begins in and to the end of the one it ends in, at most WIDEN_LINES lines each
# way (WIDEN_PAD when no boundary is that near), and never past WIDEN_CHARS, so the read-result cap keeps every line.
WIDEN_MAX_ASKED = 120  # a read of more lines than this is not widened
WIDEN_LINES = 30
WIDEN_PAD = 8
WIDEN_CHARS = 7000  # below the agent's READ_RESULT_CHARS (8,000)
CONTINUATION = re.compile(r"(?:else|elif|except|finally)\b|[)\]}]")


def widen_window(lines: list[str], start: int, end: int) -> tuple[int, int]:
    """7_11a: the 0-based window [start, end) of a script's lines moved out to whole top-level statements (see
    WIDEN_LINES); the window itself when nothing would change or the widened text would be too long."""
    def top(i: int) -> bool:
        line = lines[i]
        return bool(line.strip()) and line[0] not in " \t#" and not CONTINUATION.match(line)

    if not lines or start >= len(lines) or end - start > WIDEN_MAX_ASKED:
        return start, end
    new_start = next((i for i in range(start, max(-1, start - WIDEN_LINES - 1), -1) if top(i)),
                     max(0, start - WIDEN_PAD))
    new_end = next((i for i in range(end, min(len(lines), end + WIDEN_LINES + 1)) if top(i)),
                   min(len(lines), end + WIDEN_PAD)) if end < len(lines) else end
    while new_end > end and not lines[new_end - 1].strip():  # no trailing blank lines
        new_end -= 1
    new_end = max(new_end, end)
    if sum(len(line) + 8 for line in lines[new_start:new_end]) > WIDEN_CHARS:
        return start, end
    return new_start, new_end


def script_state(target: pathlib.Path) -> tuple[int, str]:
    """(line count, last non-empty line cut to LAST_LINE_CHARS) of a text file; (0, "") if it cannot be read."""
    try:
        lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return 0, ""
    last = next((line.strip() for line in reversed(lines) if line.strip()), "")
    return len(lines), last if len(last) <= LAST_LINE_CHARS else last[:LAST_LINE_CHARS] + "..."


OUTLINE_ITEMS = 20  # most definitions an outline lists
DEFINITION = re.compile(r"^(?:async\s+)?(?:def|class)\s+(\w+)|^if\s+__name__\s*==")


def outline(text: str) -> str:
    """'load_inputs (line 8), price (line 30), main (line 95)': the script's top-level functions and classes and its
    main block, with line numbers, so the model can aim read_file, search_file and edit_file without reading it."""
    found = []
    for n, line in enumerate(text.splitlines(), 1):
        m = DEFINITION.match(line)
        if m:
            found.append(f"{m.group(1) or 'main block'} (line {n})")
    if not found:
        return ""
    more = f", and {len(found) - OUTLINE_ITEMS} more" if len(found) > OUTLINE_ITEMS else ""
    return ". Outline: " + ", ".join(found[:OUTLINE_ITEMS]) + more


# 4_3: in 12 train runs of 4_1, 28 of 40 read_file calls read a script whose every line the model had sent itself
# (write_file and append_file calls only since it last saw it whole); each cost a request and a long result.
ALREADY_KNOWN = ("{name} is unchanged since your own {how}: its {lines} lines are exactly the text you sent, in that "
                 "order{outline}; last line: {last}\nNothing was read. To fix a line, copy it from your call into "
                 "edit_file(\"{name}\", old_text, new_text, run=true); to see numbered lines, use search_file or "
                 "read_file with an offset (repeating this exact call reads the file).")
REGION_LINES = 15  # lines shown before and after an edit


def syntax_error(text: str) -> str:
    """The first syntax error of Python source as "line N: message: source line", or "" if it parses."""
    import ast

    try:
        ast.parse(text)
        return ""
    except SyntaxError as exc:
        lines = text.splitlines()
        line = lines[exc.lineno - 1].strip() if exc.lineno and exc.lineno <= len(lines) else ""
        return f"line {exc.lineno}: {exc.msg}: {line}"


def refuse_broken(target: pathlib.Path, before: str, after: str) -> str:
    """An edit that breaks a Python file which parsed before is refused (the file stays as it was). A file that was
    already broken can always be edited, so its error can be fixed: the returned note says whether it parses now.
    (Refusing every edit that left a broken file unparseable locked two runs in a loop of reads and refused edits.)"""
    if target.suffix != ".py":
        return ""
    was, now = syntax_error(before), syntax_error(after)
    if now and not was:
        raise SyntaxError(f"edit_file: the edit would break {target.name} ({now}); the file was not changed. Fix the "
                          "new text and edit again.")
    if was and now:
        return f"\n{target.name} still has a syntax error ({now}): fix that line next."
    if was:
        return f"\n{target.name} parses again."
    return ""


def edited_region(text: str, first: int, last: int) -> str:
    """The edited lines with REGION_LINES of context, numbered, so the model sees its change in place."""
    lines = text.split("\n")
    lo, hi = max(0, first - REGION_LINES), min(len(lines), last + REGION_LINES)
    shown = "\n".join(f"{n + 1:5d}  {lines[n]}" for n in range(lo, hi))
    return f"\nlines {lo + 1}-{hi} now read:\n{shown}"


def condense_traceback(text: str, own_dirs: tuple[str, ...]) -> str:
    """Collapse runs of library frames (pandas, scipy internals) into one line so the script's own frames and the
    error message survive any later cut. Frames under own_dirs (the work directory, the helpers) are kept, and so is
    the frame that raised, the last one before an exception message."""
    lines = text.splitlines()
    frames: list[tuple[bool, list[str]]] = []  # (is_library, lines) for frame blocks; other lines pass through
    out: list[str] = []
    i = 0

    def flush() -> None:
        run: list[list[str]] = []
        for library, block in frames + [(False, [])]:
            if library:
                run.append(block)
                continue
            if run:
                if len(run) > 1:
                    out.append(f"  [... {len(run) - 1} library frame{'s' if len(run) > 2 else ''} ...]")
                out.extend(run[-1])  # the innermost library frame of the run: where the call went wrong
                run = []
            out.extend(block)
        frames.clear()

    while i < len(lines):
        m = FRAME.match(lines[i])
        if not m:
            flush()
            out.append(lines[i])
            i += 1
            continue
        block = [lines[i]]
        i += 1
        while i < len(lines) and lines[i].startswith("    ") and not FRAME.match(lines[i]):
            block.append(lines[i])  # the source line and its ^^^ markers
            i += 1
        path = m.group(1)
        own = any(path.startswith(d.rstrip("/\\") + os.sep) or path.startswith(d.rstrip("/\\") + "/") for d in own_dirs)
        frames.append((not own, block))
    flush()
    return "\n".join(out)


# 5_4: a long exception message (a pandas TypeError with a ~1,100-character array repr, t1-stable-residual v5_3 r1)
# filled the tail the observation keeps, the script's own frame was cut, and five blind edits of the wrong line
# followed. A message over MESSAGE_LIMIT is cut to its start and end, after a line naming the failing line.
MESSAGE_LIMIT = 300
MESSAGE_HEAD = 200
FRAME_LINE = re.compile(r'^\s*File "([^"]+)", line (\d+), in ')
EXCEPTION_TYPE = re.compile(r"^([A-Za-z_][\w.]*)(?::|$)")
TRACEBACK_START = "Traceback (most recent call last)"


def _message_start(lines: list[str]) -> int | None:
    """The index of the line where the last traceback's exception message starts, or None without a traceback."""
    start = max((i for i, line in enumerate(lines) if line.startswith(TRACEBACK_START)), default=None)
    if start is None:
        return None
    i = start + 1
    while i < len(lines) and (lines[i].startswith(" ") or FRAME_LINE.match(lines[i])):
        i += 1
    return i


def failing_line(text: str, own_dirs: tuple[str, ...], mine: tuple[str, ...]) -> tuple[str, str, int, str] | None:
    """(exception type, file name, line number, code line) of the last traceback in text: the innermost frame in the
    model's own files (mine: the work folder, the script's folder), else the innermost own frame (the helpers)."""
    lines = text.splitlines()
    end = _message_start(lines)
    if end is None or end >= len(lines):
        return None
    kind = EXCEPTION_TYPE.match(lines[end])
    start = max(i for i, line in enumerate(lines[:end]) if line.startswith(TRACEBACK_START))
    frames = []
    for i in range(start + 1, end):
        m = FRAME_LINE.match(lines[i])
        if m:
            code = (lines[i + 1].strip() if i + 1 < end and not FRAME_LINE.match(lines[i + 1])
                    and not lines[i + 1].strip().startswith("[...") else "")
            frames.append((m.group(1), int(m.group(2)), code))
    if not frames or not kind:
        return None

    def under(path: str, dirs: tuple[str, ...]) -> bool:
        return any(path.startswith(d.rstrip("/\\") + os.sep) or path.startswith(d.rstrip("/\\") + "/") for d in dirs)

    for dirs in (mine, own_dirs):
        hits = [f for f in frames if under(f[0], dirs)]
        if hits:
            path, number, code = hits[-1]
            return kind.group(1), os.path.basename(path), number, code
    return None


def shorten_message(text: str, where: tuple[str, str, int, str] | None) -> str:
    """Cut a final exception message longer than MESSAGE_LIMIT to its start and end, after a line naming the script's
    failing line and the exception type. Shorter messages are left as they are."""
    lines = text.splitlines()
    i = _message_start(lines)
    if i is None:
        return text
    message = "\n".join(lines[i:])
    if len(message) <= MESSAGE_LIMIT:
        return text
    short = (message[:MESSAGE_HEAD] + f" ...[{len(message) - MESSAGE_LIMIT} characters of the message cut]... "
             + message[-(MESSAGE_LIMIT - MESSAGE_HEAD):])
    head = [f"FAILED AT {where[1]} line {where[2]}: {where[3]} ({where[0]})"] if where else []
    return "\n".join(lines[:i] + head + [short])


DUMP_FRAME = re.compile(r'^\s*File "([^"]+)", line (\d+) in (\S+)')


def stuck_at(output: str, own_dirs: tuple[str, ...]) -> str:
    """4_9: for a script stopped at the time limit, where it was (the script's own lines from the faulthandler dump,
    innermost first) and its last printed lines. In train runs the model guessed which part was slow and often sped
    up the wrong one."""
    lines = output.splitlines()
    start = next((i for i, line in enumerate(lines) if line.startswith(("Fatal Python error", "Current thread"))),
                 len(lines))
    frames = []
    for line in lines[start:]:
        m = DUMP_FRAME.match(line)
        if m and any(m.group(1).startswith(d.rstrip("/") + "/") for d in own_dirs):
            frames.append(f"{os.path.basename(m.group(1))} line {m.group(2)} in {m.group(3)}")
    printed = [line for line in lines[:start] if line.strip()][-3:]
    out = ""
    if frames:
        out += "\nIt was running (innermost first): " + "; ".join(frames[:4])
    if printed:
        out += "\nIts last printed lines:\n" + "\n".join(line[:200] for line in printed)
    return out


MAX_WRITE_CHARS = 8000  # content per write_file / append_file call (about 200 lines; 4_3, was 6,000)
# 6_5: a call that arrived whole is kept up to ACCEPT_WRITE_CHARS (13 complete 9.6k-13.9k writes were refused or cut
# down in the runs that ran out of requests); past it, the fitting part is kept only if it holds KEEP_PART_SHARE of
# the content, else the call is refused as before. The prompt still asks for parts of about 180 lines.
ACCEPT_WRITE_CHARS = 8000  # 6_5b: back to 8000 (at 16000 cut replies went 26 -> 59 in 18 runs: longer writes)
KEEP_PART_SHARE = 0.6
# A call whose content runs past the 4,000-token reply limit is cut and the route returns nothing of it (fama-french
# lost 6 replies so in one run and saved no output). Super ignores size rules in prompts but follows tool refusals
# (an overwrite refusal turned it to edit_file at once), so the size is enforced here, before it gets that long.
WRITE_TOO_LONG = ("the content is {chars:,} characters, too long for one call (the limit is {limit:,}, about 200 lines; "
                  "a longer reply is cut and lost). Nothing was written. Send the first part (at most about 180 lines) "
                  "with {first}, then the rest with append_file, each with run=true.")
SCRIPT_IN_OUTPUT = ("{name} is a script: scripts go in the work folder ({work}), not in the output folder, which holds "
                    "only the deliverables. Nothing was written. Use the same call with the path \"{name}\".")


def make_tools(task_dir: pathlib.Path, workdir: pathlib.Path, timeout_seconds: float,
               import_paths: tuple[str, ...] = (), out_dir: pathlib.Path | None = None) -> dict[str, Callable[..., Any]]:
    """import_paths are added to the scripts' PYTHONPATH after the work directory (for the helpers package).
    Relative paths are taken from the work directory."""
    task_root = task_dir.resolve()
    reserved = module_names()
    # 4_3: path -> (text, how) of each file whose current text the model holds whole in its own calls (it wrote it
    # and appended to it; call arguments are never shortened in the history, read results are); an edit, which shows
    # only a region, drops it
    known: dict[str, tuple[str, str]] = {}
    pointed: set[tuple[str, str]] = set()  # (path, text) a read was already answered with ALREADY_KNOWN for
    # 5_4: script path -> (its text, (type, file, line, code)) at its last failed run, to tell a repeat after an edit
    last_failure: dict[str, tuple[str, tuple[str, str, int, str]]] = {}

    def py_outline(target: pathlib.Path, text: str) -> str:
        return outline(text) if target.suffix == ".py" else ""

    def resolve(path: str | os.PathLike) -> pathlib.Path:
        target = pathlib.Path(path)
        return target if target.is_absolute() else workdir / target

    def shadowing(folder: pathlib.Path) -> list[pathlib.Path]:
        try:
            return sorted(p for p in folder.glob("*.py") if p.stem in reserved)
        except OSError:
            return []

    def is_grader_file(path: pathlib.Path) -> bool:
        try:
            path = path.resolve()
            if task_root not in path.parents:
                return False
            return path.name in GRADER_NAMES or bool(GRADER_DIRS & set(path.relative_to(task_root).parts))
        except (OSError, ValueError):
            return False

    def in_output(target: pathlib.Path) -> bool:
        if out_dir is None:
            return False
        try:
            root = out_dir.resolve()
            return target.resolve() == root or root in target.resolve().parents
        except OSError:
            return False

    def check_size(name: str, content: str) -> None:
        if len(content) > MAX_WRITE_CHARS:
            raise Refused(WRITE_TOO_LONG.format(chars=len(content), limit=MAX_WRITE_CHARS,
                                                first="write_file" if name == "write_file" else "append_file"))

    def fitting_part(content: str, before: str, script: bool) -> str:
        """6_4: the longest run of complete leading lines of an oversized write that fits MAX_WRITE_CHARS and, for a
        script, still parses after what the file already holds (so it can run): kept instead of refusing the whole
        call, which cost a request each time (1.3 per run in the runs that ran out of requests). "" if none."""
        import ast

        lines = content.splitlines(keepends=True)
        total, cut = 0, 0
        for i, line in enumerate(lines):
            if total + len(line) > ACCEPT_WRITE_CHARS:
                break
            total += len(line)
            cut = i + 1
        joint = "\n" if before and not before.endswith("\n") else ""
        for k in range(cut, 0, -1):
            part = "".join(lines[:k])
            if not part.strip():
                return ""
            if not script:
                return part
            try:
                ast.parse(before + joint + part)
                return part
            except SyntaxError:
                continue
        return ""

    def partial_note(name: str, part: str, content: str, target: pathlib.Path) -> str:
        last = part.rstrip("\n").splitlines()[-1].strip()[:80] if part.strip() else ""
        return (f"\nNOTE: the content was {len(content):,} characters, over the {ACCEPT_WRITE_CHARS:,} limit for one call: "
                f"its first {len(part.splitlines())} complete lines were saved to {target.name} (through `{last}`). "
                f"Send the rest with append_file(\"{target.name}\", ...), starting from the line after it, in parts of "
                f"at most about 180 lines.")

    def check_write(target: pathlib.Path, new_file: bool) -> None:
        """The rules of version 04's guarded open(): no grader files, no module-shadowing script names, and (for a
        new file) no overwriting an existing non-empty script."""
        if is_grader_file(target):
            raise PermissionError(f"{target} is not part of the task inputs")
        if target.suffix == ".py" and in_output(target):
            raise Refused(SCRIPT_IN_OUTPUT.format(name=target.name, work=workdir))
        if target.suffix == ".py" and target.stem in reserved:
            raise Refused(shadow_message(target.resolve()))
        # 4_5: an existing script may be overwritten (as in 4_3). 4_4 allowed it only after a failed run: on SMA a
        # script that ran but saved nothing was refused 4 times and its outputs came on the last request, and on the
        # Black-Scholes example the churn moved into 15 new scratch scripts.

    def guarded_open(file, mode="r", *args, **kwargs):
        """open() for the python notebook (as in version 3_6): the real open(), except that it refuses the grader's
        files, a module-shadowing script name, and writing ("w") over an existing non-empty script."""
        if isinstance(file, (str, os.PathLike)):
            target = resolve(file)
            if is_grader_file(target):
                raise PermissionError(f"{file} is not part of the task inputs")
            if any(c in mode for c in "wax") and target.suffix == ".py" and in_output(target):
                raise Refused(SCRIPT_IN_OUTPUT.format(name=target.name, work=workdir))
            if any(c in mode for c in "wax") and target.suffix == ".py" and target.stem in reserved:
                raise Refused(shadow_message(target.resolve()))
        return open(file, mode, *args, **kwargs)

    def write_file(path: str, content: str) -> str:
        """Write a new file (an existing non-script file is replaced)."""
        target = resolve(path)
        check_write(target, new_file=True)
        note = ""
        if len(content) > ACCEPT_WRITE_CHARS:  # 6_4: keep the part that fits instead of refusing the call
            part = fitting_part(content, "", target.suffix == ".py")
            if len(part) < KEEP_PART_SHARE * len(content):  # 6_5: never a short prefix (ipca: 8.3k -> 7 lines)
                check_size("write_file", content)
            note, content = partial_note("write_file", part, content, target), part
        target.parent.mkdir(parents=True, exist_ok=True)
        replaced = (f", replacing its {script_state(target)[0]} lines" if target.is_file() and target.stat().st_size
                    else "")
        target.write_text(content, encoding="utf-8")
        known[str(target)] = (content, "write_file call")
        return (f"wrote {target.name} ({len(content.splitlines())} lines{replaced}){py_outline(target, content)}"
                + note)

    def append_file(path: str, content: str) -> str:
        """Append a section to a file (created if missing); a newline goes between when the file does not end in one."""
        target = resolve(path)
        check_write(target, new_file=False)
        before = target.read_text(encoding="utf-8") if target.is_file() else ""
        note = ""
        if len(content) > ACCEPT_WRITE_CHARS:  # 6_4: keep the part that fits instead of refusing the call
            part = fitting_part(content, before, target.suffix == ".py")
            if len(part) < KEEP_PART_SHARE * len(content):  # 6_5: never a short prefix
                check_size("append_file", content)
            note, content = partial_note("append_file", part, content, target), part
        target.parent.mkdir(parents=True, exist_ok=True)
        joint = "\n" if before and not before.endswith("\n") else ""
        with open(target, "a", encoding="utf-8") as fh:
            fh.write(joint + content)
        after = before + joint + content
        held = known.get(str(target))
        if not before or (held and held[0] == before):
            known[str(target)] = (after, "write_file and append_file calls" if before else "append_file call")
        else:
            known.pop(str(target), None)
        return (f"appended {len(content.splitlines())} lines to {target.name} (now {len(after.splitlines())} lines)"
                + py_outline(target, after) + note)

    def read_file(path: str, offset: int = 0, limit: int = 200) -> str:
        """Numbered lines offset+1 .. offset+limit of a text file."""
        target = resolve(path)
        if is_grader_file(target):
            raise PermissionError(f"{path} is not part of the task inputs")
        if not target.is_file():
            raise FileNotFoundError(f"read_file: no such file {target}")
        text = target.read_text(encoding="utf-8", errors="replace")
        lines = text.splitlines()
        offset, limit = int(offset), max(1, min(int(limit), READ_LIMIT))
        from_end = ""
        if offset < 0:  # 7_11a: a negative offset counts from the end (13f read -20 and -30 for the last lines and
            # got line 1 twice)
            from_end = f"\n[offset {offset} counts from the end: the last {min(-offset, len(lines))} lines]"
            offset = max(0, len(lines) + offset)
        end = min(len(lines), offset + limit)
        held = known.get(str(target))
        if offset == 0 and not from_end and held and held[0] == text and (str(target), text) not in pointed:
            pointed.add((str(target), text))  # once per file state: the same call again reads it
            _, last = script_state(target)
            return ALREADY_KNOWN.format(name=target.name, how=held[1], lines=len(lines),
                                        outline=py_outline(target, text), last=last or "(blank)")
        widened = ""
        if target.suffix == ".py" and (offset > 0 or end < len(lines)):  # 7_11a: whole top-level statements
            first, last_ = widen_window(lines, offset, end)
            if (first, last_) != (offset, end):
                widened = (f"\n[lines {offset + 1}-{end} asked for; widened to {first + 1}-{last_} to show whole "
                           "top-level statements]")
                offset, end = first, last_
        shown = "\n".join(f"{n + 1:5d}  {lines[n]}" for n in range(offset, end))
        more = f"\n[lines {offset + 1}-{end} of {len(lines)}; read on with offset={end}]" if end < len(lines) else ""
        return ((shown or f"(nothing from offset {offset}: the file has {len(lines)} lines)") + more + widened
                + from_end)

    def search_file(path: str, text: str, context: int = 2) -> str:
        """Numbered lines that contain text (plain substring, case-sensitive), each with context lines around; at
        most SEARCH_MATCHES matches. In 12 train runs read_file was 16% of all requests, mostly paging through the
        model's own script; SWE-agent found a 100-line window plus search beat showing whole files (18.0% vs 12.7%)."""
        target = resolve(path)
        if is_grader_file(target):
            raise PermissionError(f"{path} is not part of the task inputs")
        if not target.is_file():
            raise FileNotFoundError(f"search_file: no such file {target}")
        if not isinstance(text, str) or not text:
            raise ValueError("search_file: give the text to look for (a plain substring of a line)")
        lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
        context = max(0, min(int(context), 10))
        hits = [n for n, line in enumerate(lines) if text in line]
        if not hits:
            return f"no match for {text!r} in {target.name} ({len(lines)} lines)"
        shown_hits = hits[:SEARCH_MATCHES]
        keep: list[int] = []  # line numbers to show, in order, with overlapping windows merged
        for n in shown_hits:
            for k in range(max(0, n - context), min(len(lines), n + context + 1)):
                if not keep or k > keep[-1]:
                    keep.append(k)
        hit_set, out, previous = set(shown_hits), [], None
        for k in keep:
            if previous is not None and k > previous + 1:
                out.append("   --")
            out.append(f"{k + 1:5d}{'>' if k in hit_set else ' '} {lines[k]}")
            previous = k
        head = (f"{len(hits)} line(s) of {target.name} ({len(lines)} lines) contain {text!r}"
                + (f"; the first {SEARCH_MATCHES} are shown (search for something more specific)"
                   if len(hits) > SEARCH_MATCHES else "") + "; matching lines are marked >:")
        return head + "\n" + "\n".join(out)

    def run_file(path: str, timeout: float | None = None) -> str:
        """Run a Python script in real Python and return its output; raise with the full traceback if it fails."""
        script = resolve(path)
        if not script.is_file():
            raise FileNotFoundError(f"run_file: no such script {script}")
        for folder in {script.parent, workdir}:
            bad = shadowing(folder)
            if bad:  # also catches files a script wrote itself, which bypass write_file
                raise Refused(shadow_message(bad[0]) + f" Rename it first, for example "
                              f"os.rename('{bad[0].name}', '{bad[0].stem}_task.py') in a script.")
        limit = min(float(timeout or timeout_seconds), timeout_seconds)
        env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(workdir), *import_paths]), PYTHONDONTWRITEBYTECODE="1",
                   PYTHONFAULTHANDLER="1", PYTHONUNBUFFERED="1")  # 4_9: at a timeout, where it was and what it printed
        # 7_10: no core file at the SIGABRT below (the faulthandler traceback still prints): under WSL each one wrote a
        # dump of the whole process to the host (5.3 GB in an hour of runs), and a default core_pattern writes it
        # into the small /tmp workdir. RLIMIT_CORE = 1 also stops a piped core_pattern (0 does not).
        own_group = {"start_new_session": True, "preexec_fn": no_core_dump} if os.name == "posix" else {}
        text_now = script.read_text(encoding="utf-8", errors="replace")
        # 4_14: after an append, only the new lines run, with the variables the earlier lines left (a slow first stage
        # is not paid again after every change: evt-pot-var timed out four times in a row rerunning its backtest)
        mode, header = "full", ""
        kept = kept_state(workdir, script)
        if kept and 0 < kept.get("ran_chars", 0) < len(text_now) and hashlib.sha256(
                text_now[:kept["ran_chars"]].encode("utf-8")).hexdigest() == kept.get("ran_sha"):
            mode = f"rest:{kept['ran_chars']}"
            first = text_now[:kept["ran_chars"]].count("\n") + 1
            header = (f"(only the new lines {first}-{len(text_now.splitlines())} ran; the variables from the earlier "
                      "lines were kept)\n")

        def launch(how: str, seconds: float):
            proc = subprocess.Popen([sys.executable, str(RUNNER), str(script), str(state_dir(workdir, script)), how],
                                    cwd=workdir, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT, **own_group)
            try:
                out, _ = proc.communicate(timeout=seconds)
                return proc.returncode, out
            except subprocess.TimeoutExpired:
                partial = b""
                try:
                    if os.name == "posix":
                        os.kill(proc.pid, signal.SIGABRT)  # the faulthandler dump, then the group is killed
                        try:
                            partial, _ = proc.communicate(timeout=3)
                        except subprocess.TimeoutExpired:
                            pass
                        os.killpg(proc.pid, signal.SIGKILL)
                    else:
                        proc.kill()
                    more, _ = proc.communicate(timeout=5)
                    partial = partial or more or b""
                except Exception:
                    pass
                raise TimeoutError(f"run_file: {script.name} was stopped after {seconds:.0f}s. It is too slow: time it "
                                   "on one case, vectorize, or use a smaller grid; do not rerun it unchanged."
                                   + stuck_at(partial.decode("utf-8", errors="replace"),
                                              (str(workdir), str(script.parent))))

        import time as _time
        began = _time.monotonic()
        code, raw = launch(mode, limit)
        if code == 3:  # the new lines could not run on their own: the whole script runs
            header = ""
            code, raw = launch("full", max(1.0, limit - (_time.monotonic() - began)))
        text = raw.decode("utf-8", errors="replace").strip() or "(no output)"
        repeat = ""
        if code:
            own_dirs = (str(workdir), str(script.parent), *import_paths)
            text = condense_traceback(text, own_dirs)
            where = failing_line(text, own_dirs, (str(workdir), str(script.parent)))
            text = shorten_message(text, where)
            last = last_failure.pop(str(script), None)
            if where and last and last[0] != text_now and last[1][0] == where[0] and (
                    last[1][1:3] == where[1:3] or (where[3] and last[1][1] == where[1] and last[1][3] == where[3])):
                repeat = f"\n[same error as before at line {where[2]}: your edit did not reach the cause]"
            if where:
                last_failure[str(script)] = (text_now, where)
        else:
            last_failure.pop(str(script), None)
        if len(text) > RESULT_LIMIT:
            text = text[:1000] + f"\n...[{len(text) - RESULT_LIMIT} characters cut]...\n" + text[-(RESULT_LIMIT - 1000):]
        if code in (-9, -11, 137, 139):  # 4_16: killed by the system, with no traceback
            text += ("\n[The script was killed by the operating system (exit code {code}), most likely out of memory: "
                     "look for an accidentally huge array, such as an (N, 1) array combined with an (N,) array, which "
                     "broadcasts to N x N. Print .shape before the arithmetic and reduce the size.]").format(code=code)
        if code and "NameError" in text:  # 6_4: every undefined name at once, not one per request
            others = undefined_names(text_now)
            if others:
                repeat += ("\n[names used in " + script.name + " but defined nowhere in it: " + ", ".join(others[:12])
                           + " — define or import them all in this fix]")
        if code:
            raise ScriptFailed(f"{script.name} failed (exit code {code}):\n{header}{text}{repeat}")
        return header + text

    def edit_file(path: str, old_text: str, new_text: str, replace_all: bool = False) -> str:
        """Replace old_text with new_text in a file (exact match first, then a match that ignores trailing spaces,
        Unicode forms and typographic quotes and dashes); old_text must occur once unless replace_all=True."""
        old, new = old_text, new_text
        target = resolve(path)
        if is_grader_file(target):
            raise PermissionError(f"{path} is not part of the task inputs")
        if not target.is_file():
            raise FileNotFoundError(f"edit_file: no such file {target}")
        text = target.read_text(encoding="utf-8")
        known.pop(str(target), None)  # 4_3: the model sees only the edited region from here on
        count = text.count(old) if old else 0
        if count == 0 and old:
            loose_text, loose_old = loosen(text), loosen(old)
            if loose_old and loose_text.count(loose_old):
                text, count, old = loose_text, loose_text.count(loose_old), loose_old
                new = loosen(new)
        if count == 0 and old:
            same = same_lines_block(text, old)  # 4_9: the same lines at another indent, re-indented
            if same is not None:
                first, last = same
                lines = text.split("\n")
                body = new[:-1] if new.endswith("\n") else new
                replacement = reindent(body, old, lines[first])
                matched = lines[first:last + 1]
                lines[first:last + 1] = replacement.split("\n")
                result = "\n".join(lines)
                how = "the new text was shifted to the file's indentation"
                if target.suffix == ".py" and syntax_error(result) and not syntax_error(text):  # 7_21c
                    split = reindent_split(body, old, matched)
                    if split is not None:
                        alt = text.split("\n")
                        alt[first:last + 1] = split.split("\n")
                        if not syntax_error("\n".join(alt)):
                            replacement, result = split, "\n".join(alt)
                            how = SPLIT_SHIFT_MARK + " to the file's indentation"
                note = refuse_broken(target, text, result)
                target.write_text(result, encoding="utf-8")
                return (f"edited {target.name}: lines {first + 1}-{last + 1} replaced (matched apart from indentation; "
                        f"{how})"
                        + edited_region(result, first, first + len(replacement.split("\n"))) + note)
            block = anchored_block(text, old)
            if block is not None:  # first and last lines match one block, and most of the middle does
                first, last, similarity = block
                lines = text.split("\n")
                replacement = reindent(new[:-1] if new.endswith("\n") else new, old, lines[first])
                lines[first:last + 1] = replacement.split("\n")
                result = "\n".join(lines)
                note = refuse_broken(target, text, result)
                target.write_text(result, encoding="utf-8")
                return (f"edited {target.name}: lines {first + 1}-{last + 1} replaced, matched by their first and last "
                        f"lines (the lines between matched only {similarity:.0%}; check the result)"
                        + edited_region(result, first, first + len(replacement.split("\n"))) + note)
        if count == 0:
            raise ValueError(f"edit_file: could not find the old text in {target.name}. It must match the file exactly, "
                             f"including indentation.{closest_region(text, old)}")
        if count > 1 and not replace_all:
            raise ValueError(f"edit_file: the old text occurs {count} times in {target.name}; include more surrounding "
                             "lines so it is unique, or pass replace_all=True.")
        start = text.index(old)
        result = text.replace(old, new) if replace_all else text.replace(old, new, 1)
        note = refuse_broken(target, text, result)
        target.write_text(result, encoding="utf-8")
        first = text[:start].count("\n")
        return (f"edited {target.name}: {count if replace_all else 1} replacement(s)"
                + edited_region(result, first, first + new.count("\n") + 1) + note)

    return {"write_file": write_file, "append_file": append_file, "edit_file": edit_file, "run_file": run_file,
            "read_file": read_file, "search_file": search_file, "open": guarded_open}


def undefined_names(source: str) -> list[str]:
    """6_4: names a script reads that nothing in it defines (no assignment, import, def, class, parameter, loop or
    comprehension target, global) and that are not builtins, in order of first use; [] if it does not parse."""
    import ast
    import builtins

    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []
    defined = set(dir(builtins)) | {"__file__", "__name__", "__builtins__"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
            defined.add(node.id)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            defined.add(node.name)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            defined.update((a.asname or a.name).split(".")[0] for a in node.names)
        elif isinstance(node, ast.arg):
            defined.add(node.arg)
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            defined.update(node.names)
        elif isinstance(node, ast.ExceptHandler) and node.name:
            defined.add(node.name)
    seen: list[str] = []
    for node in ast.walk(tree):
        if (isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load) and node.id not in defined
                and node.id not in seen):
            seen.append(node.id)
    if any(isinstance(n, ast.ImportFrom) and any(a.name == "*" for a in n.names) for n in ast.walk(tree)):
        return []  # a star import may define anything
    return seen
