"""Functions handed to the model's Python session (smolagents' interpreter) as plain callables.

- open(): the real open(), except that it refuses the grader's files (checks/, card.toml, manifest.json).
- run_file(path): runs a script once in real Python and returns what it printed. If the script fails, it raises with
  the traceback (file, line and source; runs of library frames collapsed so the script's own lines survive any cut),
  so the model sees exactly where the error is. smolagents' own
  interpreter reports only the top-level line and rejects some Python, so the main solution belongs in a script.
  A script that runs past the time limit is stopped together with any processes it started.
"""
from __future__ import annotations

import os
import pathlib
import re
import signal
import subprocess
import sys
import time
import unicodedata
from typing import Any, Callable

GRADER_NAMES = {"card.toml", "manifest.json"}
GRADER_DIRS = {"checks"}
RESULT_LIMIT = 6000  # characters of script output returned; the step observation is cut further by the agent


class ScriptFailed(RuntimeError):
    """A script run by run_file exited with an error; the message holds its output and traceback."""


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


LOG_CAP_BYTES = 1_000_000  # head and tail of a script's output kept in logs/run_N.log


def save_log(path: pathlib.Path, raw: bytes) -> str:
    """Keep a script's whole output in the work directory, so the model can read any part that was cut."""
    if len(raw) > LOG_CAP_BYTES:  # a chatty script must not fill /tmp (64 MB) for the rest of the run
        raw = (raw[:LOG_CAP_BYTES // 5] + b"\n...[output cut to keep the log small]...\n"
               + raw[-(LOG_CAP_BYTES - LOG_CAP_BYTES // 5):])
    text = raw.decode("utf-8", errors="replace")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    except OSError:
        try:
            path.unlink()
        except OSError:
            pass
    return text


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
        return " Print the lines around it first."
    start, end = max(0, best - 2), min(len(lines), best + len(olds) + 3)
    shown = "\n".join(f"{n + 1:4d}: {lines[n]}" for n in range(start, end))
    return f" The closest region is lines {start + 1}-{end}; copy the old text from it exactly:\n{shown}"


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


def make_tools(task_dir: pathlib.Path, workdir: pathlib.Path, timeout_seconds: float,
               import_paths: tuple[str, ...] = ()) -> dict[str, Callable[..., Any]]:
    """import_paths are added to the scripts' PYTHONPATH after the work directory (for the helpers package)."""
    task_root = task_dir.resolve()
    reserved = module_names()
    runs = {"n": 0}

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

    def guarded_open(file, mode="r", *args, **kwargs):
        if isinstance(file, (str, os.PathLike)) and is_grader_file(pathlib.Path(file)):
            raise PermissionError(f"{file} is not part of the task inputs")
        if (isinstance(file, (str, os.PathLike)) and any(c in mode for c in "wax")
                and pathlib.Path(file).suffix == ".py" and pathlib.Path(file).stem in reserved):
            raise ValueError(shadow_message(pathlib.Path(file).resolve()))
        return open(file, mode, *args, **kwargs)

    def run_file(path: str, timeout: float | None = None) -> str:
        """Run a Python script in real Python and return its output; raise with the full traceback if it fails."""
        script = pathlib.Path(path)
        script = script if script.is_absolute() else workdir / script
        if not script.is_file():
            raise FileNotFoundError(f"run_file: no such script {script}")
        for folder in {script.parent, workdir}:
            bad = shadowing(folder)
            if bad:  # also catches files written with pathlib, which bypasses open()
                raise ValueError(shadow_message(bad[0]) + f" Rename it first, for example "
                                 f"os.rename('{bad[0].name}', '{bad[0].stem}_task.py').")
        limit = min(float(timeout or timeout_seconds), timeout_seconds)
        env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(workdir), *import_paths]), PYTHONDONTWRITEBYTECODE="1")
        own_group = {"start_new_session": True} if os.name == "posix" else {}
        runs["n"] += 1
        log_path = workdir / "logs" / f"run_{runs['n']}.log"
        started = time.monotonic()
        proc = subprocess.Popen([sys.executable, str(script)], cwd=workdir, env=env, stdin=subprocess.DEVNULL,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, **own_group)
        try:
            raw, _ = proc.communicate(timeout=limit)
        except subprocess.TimeoutExpired:
            raw = b""
            try:
                if os.name == "posix":
                    os.killpg(proc.pid, signal.SIGKILL)
                else:
                    proc.kill()
                raw, _ = proc.communicate(timeout=5)
            except Exception:
                pass
            partial = save_log(log_path, raw)
            tail = partial[-1500:] if partial else "(no output)"
            raise TimeoutError(f"run_file: {script.name} was stopped after {limit:.0f}s. It is too slow: time it on one "
                               "case, vectorize, or use a smaller grid; do not rerun it unchanged. Partial output "
                               f"(last part):\n{tail}\n[stopped after {limit:.0f} s; full output: logs/{log_path.name}]")
        elapsed = time.monotonic() - started
        full = save_log(log_path, raw)
        text = full.strip() or "(no output)"
        if proc.returncode:
            text = condense_traceback(text, (str(workdir), str(script.parent), *import_paths))
        if len(text) > RESULT_LIMIT:
            text = text[:1000] + f"\n...[{len(text) - RESULT_LIMIT} characters cut]...\n" + text[-(RESULT_LIMIT - 1000):]
        trailer = f"\n[exit {proc.returncode}, {elapsed:.1f} s; full output: logs/{log_path.name}]"
        if proc.returncode:
            raise ScriptFailed(f"{script.name} failed (exit code {proc.returncode}):\n{text}{trailer}")
        return text + trailer

    def edit_file(path: str, old: str, new: str, replace_all: bool = False) -> str:
        """Replace the text old with new in a file (exact match first, then a match that ignores trailing spaces,
        Unicode forms and typographic quotes and dashes); old must occur once unless replace_all=True."""
        target = pathlib.Path(path)
        target = target if target.is_absolute() else workdir / target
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
                target.write_text("\n".join(lines), encoding="utf-8")
                return (f"edited {target.name}: lines {first + 1}-{last + 1} replaced, matched by their first and last "
                        f"lines (the lines between matched only {similarity:.0%}; check the result)")
        if count == 0:
            raise ValueError(f"edit_file: could not find the old text in {target.name}. It must match the file exactly, "
                             f"including indentation.{closest_region(text, old)}")
        if count > 1 and not replace_all:
            raise ValueError(f"edit_file: the old text occurs {count} times in {target.name}; include more surrounding "
                             "lines so it is unique, or pass replace_all=True.")
        target.write_text(text.replace(old, new) if replace_all else text.replace(old, new, 1), encoding="utf-8")
        return f"edited {target.name}: {count if replace_all else 1} replacement(s)"

    return {"open": guarded_open, "run_file": run_file, "edit_file": edit_file}
