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

    return {"open": guarded_open, "run_file": run_file}
