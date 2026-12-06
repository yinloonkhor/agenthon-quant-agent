"""File and script tools behind the model's native tool calls (agent version 05, tool calling).

- write_file / append_file: write a new file or append a section. Refused: the grader's files (checks/, card.toml,
  manifest.json), a .py name that would shadow a Python module, and overwriting an existing non-empty .py script
  (an existing script is changed with edit_file, as in OpenHands, OpenCode, Codex and Qwen Code).
- edit_file: targeted replacement (exact match, then a forgiving match, then a block-anchor match), refused if the
  edit would break a .py file's syntax; returns the edited region, numbered.
- run_file(path): runs a script once in real Python and returns what it printed. If the script fails, it raises with
  the traceback (file, line and source; runs of library frames collapsed so the script's own lines survive any cut).
  A script that runs past the time limit is stopped together with any processes it started.
- read_file: numbered lines of a text file.
- open (for the python notebook, version 3_8): the real open(), refusing the grader's files, module-shadowing script
  names and writing over an existing non-empty script.
Every function raises on failure; the agent loop turns the exception's message into the tool result.
"""
from __future__ import annotations

import os
import pathlib
import re
import signal
import subprocess
import sys
import unicodedata
from typing import Any, Callable

GRADER_NAMES = {"card.toml", "manifest.json"}
GRADER_DIRS = {"checks"}
RESULT_LIMIT = 6000  # characters of script output returned; the step observation is cut further by the agent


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


REWRITE_REFUSED = ("{name} already exists, so it was not overwritten. Change it with edit_file(\"{name}\", "
                   "old_text, new_text), or add a new section with append_file(\"{name}\", content). To start again "
                   "from scratch, write a new file such as {stem}_2.py.")
READ_LIMIT = 400  # most lines read_file returns at once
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


MAX_WRITE_CHARS = 6000  # content per write_file / append_file call (about 150 lines)
# A call whose content runs past the 4,000-token reply limit is cut and the route returns nothing of it (fama-french
# lost 6 replies so in one run and saved no output). Super ignores size rules in prompts but follows tool refusals
# (an overwrite refusal turned it to edit_file at once), so the size is enforced here, before it gets that long.
WRITE_TOO_LONG = ("the content is {chars:,} characters, too long for one call (the limit is {limit:,}, about 150 lines; "
                  "a longer reply is cut and lost). Nothing was written. Send the first part (at most about 120 lines) "
                  "with {first}, then the rest with append_file, each with run=true.")
SCRIPT_IN_OUTPUT = ("{name} is a script: scripts go in the work folder ({work}), not in the output folder, which holds "
                    "only the deliverables. Nothing was written. Use the same call with the path \"{name}\".")


def make_tools(task_dir: pathlib.Path, workdir: pathlib.Path, timeout_seconds: float,
               import_paths: tuple[str, ...] = (), out_dir: pathlib.Path | None = None) -> dict[str, Callable[..., Any]]:
    """import_paths are added to the scripts' PYTHONPATH after the work directory (for the helpers package).
    Relative paths are taken from the work directory."""
    task_root = task_dir.resolve()
    reserved = module_names()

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

    def check_write(target: pathlib.Path, new_file: bool) -> None:
        """The rules of version 04's guarded open(): no grader files, no module-shadowing script names, and (for a
        new file) no overwriting an existing non-empty script."""
        if is_grader_file(target):
            raise PermissionError(f"{target} is not part of the task inputs")
        if target.suffix == ".py" and in_output(target):
            raise Refused(SCRIPT_IN_OUTPUT.format(name=target.name, work=workdir))
        if target.suffix == ".py" and target.stem in reserved:
            raise Refused(shadow_message(target.resolve()))
        if new_file and target.suffix == ".py" and target.is_file() and target.stat().st_size > 0:
            # Super resent its whole 10-13k-character script after every error and lost most replies to the output
            # limit; OpenHands' create refuses an existing file too.
            raise FileExistsError(REWRITE_REFUSED.format(name=target.name, stem=target.stem))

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
            if "w" in mode and target.suffix == ".py" and target.is_file() and target.stat().st_size > 0:
                raise FileExistsError(REWRITE_REFUSED.format(name=target.name, stem=target.stem))
        return open(file, mode, *args, **kwargs)

    def write_file(path: str, content: str) -> str:
        """Write a new file (an existing non-script file is replaced)."""
        target = resolve(path)
        check_write(target, new_file=True)
        check_size("write_file", content)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return f"wrote {target.name} ({len(content.splitlines())} lines)"

    def append_file(path: str, content: str) -> str:
        """Append a section to a file (created if missing); a newline goes between when the file does not end in one."""
        target = resolve(path)
        check_write(target, new_file=False)
        check_size("append_file", content)
        target.parent.mkdir(parents=True, exist_ok=True)
        before = target.read_text(encoding="utf-8") if target.is_file() else ""
        joint = "\n" if before and not before.endswith("\n") else ""
        with open(target, "a", encoding="utf-8") as fh:
            fh.write(joint + content)
        return f"appended {len(content.splitlines())} lines to {target.name} (now {len((before + joint + content).splitlines())} lines)"

    def read_file(path: str, offset: int = 0, limit: int = 200) -> str:
        """Numbered lines offset+1 .. offset+limit of a text file."""
        target = resolve(path)
        if is_grader_file(target):
            raise PermissionError(f"{path} is not part of the task inputs")
        if not target.is_file():
            raise FileNotFoundError(f"read_file: no such file {target}")
        lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
        offset, limit = max(0, int(offset)), max(1, min(int(limit), READ_LIMIT))
        end = min(len(lines), offset + limit)
        shown = "\n".join(f"{n + 1:5d}  {lines[n]}" for n in range(offset, end))
        more = f"\n[lines {offset + 1}-{end} of {len(lines)}; read on with offset={end}]" if end < len(lines) else ""
        return (shown or f"(nothing from offset {offset}: the file has {len(lines)} lines)") + more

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
        env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(workdir), *import_paths]), PYTHONDONTWRITEBYTECODE="1")
        own_group = {"start_new_session": True} if os.name == "posix" else {}
        proc = subprocess.Popen([sys.executable, str(script)], cwd=workdir, env=env, stdin=subprocess.DEVNULL,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, **own_group)
        try:
            raw, _ = proc.communicate(timeout=limit)
        except subprocess.TimeoutExpired:
            try:
                if os.name == "posix":
                    os.killpg(proc.pid, signal.SIGKILL)
                else:
                    proc.kill()
                proc.communicate(timeout=5)
            except Exception:
                pass
            raise TimeoutError(f"run_file: {script.name} was stopped after {limit:.0f}s. It is too slow: time it on one "
                               "case, vectorize, or use a smaller grid; do not rerun it unchanged.")
        text = raw.decode("utf-8", errors="replace").strip() or "(no output)"
        if proc.returncode:
            text = condense_traceback(text, (str(workdir), str(script.parent), *import_paths))
        if len(text) > RESULT_LIMIT:
            text = text[:1000] + f"\n...[{len(text) - RESULT_LIMIT} characters cut]...\n" + text[-(RESULT_LIMIT - 1000):]
        if proc.returncode:
            raise ScriptFailed(f"{script.name} failed (exit code {proc.returncode}):\n{text}")
        return text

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
        count = text.count(old) if old else 0
        if count == 0 and old:
            loose_text, loose_old = loosen(text), loosen(old)
            if loose_old and loose_text.count(loose_old):
                text, count, old = loose_text, loose_text.count(loose_old), loose_old
                new = loosen(new)
        if count == 0 and old:
            block = anchored_block(text, old)
            if block is not None:  # first and last lines match one block, and most of the middle does
                first, last, similarity = block
                lines = text.split("\n")
                replacement = new[:-1] if new.endswith("\n") else new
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
            "read_file": read_file, "open": guarded_open}
