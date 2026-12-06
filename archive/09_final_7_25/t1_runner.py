"""Runs one of the model's scripts for the harness (4_14), in its own process, and keeps its state between runs.

Usage: python t1_runner.py SCRIPT STATE_DIR MODE
  MODE "full": run the whole script.
  MODE "rest:N": restore the variables saved after the last successful run (which ran the first N characters of the
  script), then run only the rest. Line numbers in tracebacks are the script's own.
After a run that ends without an error, the script's variables (data, functions, classes; modules by name; the numpy
and random generator states) are saved to STATE_DIR for the next run, with what they are in state.json. Exit codes:
0 ok, 1 the script failed (traceback printed), 3 the rest could not run on its own (the harness then runs the whole
script), 2 bad usage.
"""
import hashlib
import json
import os
import pathlib
import sys
import traceback
import types

# 5_1: the work folder is the platform's 64 MB in-memory /tmp, shared with scripts and the agent's files; with 40 MB
# the new state beside the old one filled it ("No space left on device" on the next append), so caps are lower and
# the old state is removed before the new one is written
MAX_VAR_BYTES = 12 * 1024 * 1024  # a larger variable is not kept
MAX_TOTAL_BYTES = 16 * 1024 * 1024
SKIP_NAMES = {"__builtins__", "__loader__", "__spec__", "__cached__", "__doc__", "__package__"}


def describe(value) -> str:
    """A short type and shape, for the harness's note to the model."""
    shape = getattr(value, "shape", None)
    if shape is not None:
        return f"{type(value).__name__} {tuple(shape)}"
    if isinstance(value, (list, tuple, dict, set)):
        return f"{type(value).__name__} of {len(value)}"
    if isinstance(value, (int, float, str, bool)):
        return type(value).__name__
    return type(value).__name__


def text_sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _cheap_size(value) -> int:
    """7_22: the in-memory size of a numpy array or pandas object without pickling it (0 when unknown)."""
    try:
        n = getattr(value, "nbytes", None)
        if isinstance(n, int):
            return n
        usage = getattr(value, "memory_usage", None)
        if callable(usage) and hasattr(value, "shape"):
            total = usage(index=True, deep=False)
            return int(total.sum()) if hasattr(total, "sum") else int(total)
    except Exception:
        pass
    return 0


def save_state(g: dict, state_dir: pathlib.Path, ran_chars: int, ran_sha: str) -> None:
    import cloudpickle

    state_dir.mkdir(parents=True, exist_ok=True)
    kept, modules, skipped, total = {}, {}, [], 0
    for name, value in list(g.items()):
        if name in SKIP_NAMES or (name.startswith("__") and name.endswith("__")):
            continue
        if isinstance(value, types.ModuleType):
            modules[name] = value.__name__
            continue
        if _cheap_size(value) > MAX_VAR_BYTES:  # 7_22: skip a big array before pickling it (0.8 GB took ~1.6 s)
            skipped.append(name)
            continue
        try:
            blob = cloudpickle.dumps(value)
        except Exception:
            skipped.append(name)
            continue
        if len(blob) > MAX_VAR_BYTES or total + len(blob) > MAX_TOTAL_BYTES:
            skipped.append(name)
            continue
        kept[name] = blob
        total += len(blob)
    rng = {}
    try:
        import numpy as np
        rng["numpy"] = np.random.get_state()
    except Exception:
        pass
    import random
    rng["random"] = random.getstate()
    tmp = state_dir / "state.pkl.tmp"
    for old in ("state.pkl", "state.json"):  # never two states on the small disk at once
        try:
            (state_dir / old).unlink()
        except OSError:
            pass
    with open(tmp, "wb") as fh:
        cloudpickle.dump({"vars": kept, "modules": modules, "rng": rng, "ran_chars": ran_chars}, fh)
    os.replace(tmp, state_dir / "state.pkl")
    shown = {}
    for name in kept:
        try:
            shown[name] = describe(g[name])
        except Exception:
            shown[name] = "?"
    (state_dir / "state.json").write_text(json.dumps({"ran_chars": ran_chars, "ran_sha": ran_sha, "vars": shown,
                                                      "skipped": skipped}),
                                          encoding="utf-8")


def load_state(g: dict, state_dir: pathlib.Path) -> list[str]:
    """Restore saved variables into g; returns the names that were not kept (too large or not picklable)."""
    import cloudpickle
    import importlib
    import random

    with open(state_dir / "state.pkl", "rb") as fh:
        state = cloudpickle.load(fh)
    for name, module in state["modules"].items():
        g[name] = importlib.import_module(module)
    for name, blob in state["vars"].items():
        g[name] = cloudpickle.loads(blob)
    if "numpy" in state["rng"]:
        import numpy as np
        np.random.set_state(state["rng"]["numpy"])
    random.setstate(state["rng"]["random"])
    meta = json.loads((state_dir / "state.json").read_text(encoding="utf-8"))
    return meta.get("skipped", [])


def numpy_safe_json() -> None:
    """5_4: json.dump/json.dumps accept numpy scalars and arrays (np.bool_ -> bool, np.integer -> int, np.floating ->
    float, ndarray -> list; NaN stays NaN as json writes it). Only JSONEncoder.default changes, which json calls just
    for objects it cannot write itself, so every other output is unchanged. mc-greek-surface (v5_3 r1): json.dump
    raised on a numpy bool_ halfway through consistency.json and left an invalid file, which cost two requests."""
    original = json.JSONEncoder.default

    def default(self, o):
        np = sys.modules.get("numpy")  # a script that never imported numpy has no numpy values
        if np is not None:
            if isinstance(o, np.bool_):
                return bool(o)
            if isinstance(o, np.integer):
                return int(o)
            if isinstance(o, np.floating):
                return float(o)
            if isinstance(o, np.ndarray):
                return o.tolist()
        return original(self, o)

    json.JSONEncoder.default = default


def main() -> int:
    if len(sys.argv) != 4:
        print("usage: t1_runner.py SCRIPT STATE_DIR MODE", file=sys.stderr)
        return 2
    script, state_dir, mode = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]), sys.argv[3]
    text = script.read_text(encoding="utf-8")
    sys.path[0] = str(script.parent)  # as `python script.py` would have it
    sys.argv = [str(script)]
    numpy_safe_json()
    g = {"__name__": "__main__", "__file__": str(script), "__builtins__": __builtins__}
    start = 0
    if mode.startswith("rest:"):
        start = int(mode[5:])
        rest = text[start:]
        try:
            code = compile("\n" * text[:start].count("\n") + rest, str(script), "exec")
        except SyntaxError:
            return 3  # the new part does not stand alone (for example it continues an indented block)
        skipped = load_state(g, state_dir)
        names = set(code.co_names)
        if names & set(skipped):
            return 3  # it needs a variable that could not be kept
    else:
        code = compile(text, str(script), "exec")
    try:
        exec(code, g)
    except SystemExit as exc:
        if exc.code not in (None, 0):
            print(f"SystemExit: {exc.code}", file=sys.stderr)
            return 1
    except BaseException:
        kind, value, tb = sys.exc_info()
        if mode.startswith("rest:") and isinstance(value, NameError):
            return 3  # a name the new part needs was not kept: the harness runs the whole script
        traceback.print_exception(kind, value, tb.tb_next)  # without this runner's own frame
        return 1
    sys.stdout.flush()
    try:
        save_state(g, state_dir, len(text), text_sha(text))
    except Exception as exc:  # the run itself succeeded; the next run is then a full one
        print(f"[state not saved: {type(exc).__name__}: {exc}]", file=sys.stderr)
        for leftover in ("state.pkl", "state.pkl.tmp", "state.json"):
            try:
                (state_dir / leftover).unlink()
            except OSError:
                pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
