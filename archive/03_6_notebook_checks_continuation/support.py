"""Task-side helpers for the smolagents agent: input previews, offline skills, environment facts and canary safety.

Copied from the archived first agent (archive/01_opencode_style_agent/agent.py), where they were tested; this module
does not import that agent.
"""
from __future__ import annotations

import csv
import os
import pathlib
import re
import sys


def log(msg: str) -> None:
    print(f"[smol] {msg}", file=sys.stderr, flush=True)


SKIP_NAMES = {"card.toml", "manifest.json"}  # card.toml carries the canary: never show it to the model
SKIP_DIRS = {"checks", "__pycache__"}
PREVIEW_CHARS = 1200
PREVIEW_TOTAL = 10000
DEFAULT_TIMEOUT_SEC = 1800
CANARY_GUIDS: set[str] = set()  # filled from the card at start; never logged or sent anywhere
SKILLS_DIR = pathlib.Path(__file__).resolve().parent / "skills"
PANDAS_ATTR_FALLBACK = {"T", "size", "count", "index", "values", "shape", "ndim", "dtype", "dtypes", "columns", "empty",
                        "name", "std", "mean", "sum", "min", "max", "abs", "rank", "first", "last", "all", "any", "round",
                        "diff", "shift", "copy", "apply", "map", "where", "mask", "loc", "iloc", "at", "iat", "axes"}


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
    import importlib.metadata

    for dist, label in (("statsmodels", "statsmodels"), ("scikit-learn", "scikit-learn"), ("arch", "arch"),
                        ("pyarrow", "pyarrow")):
        try:
            versions.append(f"{label} {importlib.metadata.version(dist)}")
        except Exception:
            pass
    if not versions:
        return ""
    text = (f"\n\nENVIRONMENT (probed in this image): Python {sys.version.split()[0]}, " + ", ".join(versions) + ". "
            "These are the versions: do not spend a step checking them or the environment (np.__version__ and other "
            "dunder attributes are refused in the session).")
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


def input_files(task_dir: pathlib.Path) -> list[pathlib.Path]:
    """The task's input files (not the instruction, the card or the grader's files)."""
    files = []
    for path in sorted(task_dir.rglob("*")):
        rel = path.relative_to(task_dir)
        if path.is_file() and path.name not in SKIP_NAMES and not SKIP_DIRS & set(rel.parts) \
                and path.name != "instruction.md":
            files.append(path)
    return files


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
        # the full path: with paths relative to the task folder, Super guessed /app/data/... and /app/environment and
        # lost requests to FileNotFoundError (fama-french, FX)
        lines.append(f"- {path.as_posix()} ({path.stat().st_size} bytes)")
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


def load_skills() -> tuple[str, list[str], list[tuple[str, str]], dict[str, str]]:
    """Skills in two levels. Returns (always_text, always_names, cards, bodies): skills marked `always: true` in
    full, a (name, description) card for every other skill, and those skills' full text for load_skill(). Files are
    baked into the image; nothing here makes a model request.

    AGENT_SKILLS is an evaluation switch: "all" (default) as above; "none" gives nothing; "name+name" gives exactly
    those skills in full and no cards."""
    forced = os.environ.get("AGENT_SKILLS", "all").strip().lower()
    skill_dirs = sorted(p for p in SKILLS_DIR.glob("*") if (p / "SKILL.md").is_file())
    always: list[tuple[str, str]] = []
    cards: list[tuple[str, str]] = []
    bodies: dict[str, str] = {}
    for skill_dir in skill_dirs:
        meta, body = parse_skill(skill_dir)
        name = meta.get("name", skill_dir.name)
        text = scrub(skill_text(skill_dir, meta, body))
        if forced == "none":
            continue
        if forced != "all":
            if skill_dir.name in forced.split("+"):
                always.append((name, text))
            continue
        if meta.get("always", "").lower() == "true":
            always.append((name, text))
        else:
            cards.append((name, meta.get("description", "")))
            bodies[name] = text
    return "\n\n".join(t for _, t in always), [n for n, _ in always], cards, bodies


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


# --- Output checks run by the harness after each step: the model's own checks passed wrong outputs (R2E-Gym calls
# this "low distinguishability"), so plain facts about the saved files are checked here and reported to it.
OUTPUT_PATH = re.compile(r"(?:/app/output|(?<![\w/])/output)/([A-Za-z0-9_.\-/]+\.[A-Za-z0-9]+)")
SCORER_FILES = ("reward.json", "pytest_report.json")


def _bad_numbers(value, where: str, found: list[str]) -> None:
    """Collect NaN and infinite numbers (JSON allows them as NaN/Infinity) and empty values, with their key path."""
    import math

    if isinstance(value, float) and not math.isfinite(value):
        found.append(f"{where} is {value}")
    elif isinstance(value, dict):
        if not value:
            found.append(f"{where} is an empty object")
        for key, inner in value.items():
            _bad_numbers(inner, f"{where}.{key}" if where else str(key), found)
    elif isinstance(value, list):
        for i, inner in enumerate(value[:2000]):
            _bad_numbers(inner, f"{where}[{i}]", found)
    elif value is None or value == "":
        found.append(f"{where} is {'null' if value is None else 'an empty string'}")


OUTPUT_HEADING = re.compile(r"^(#{1,6})\s+(.*)$")
FILE_NAME = re.compile(r"`([A-Za-z0-9_.\-/]+\.(?:json|csv|parquet|png|txt|md|html|npy|npz|pkl|xlsx))`")


def named_outputs(instruction: str, inputs: frozenset[str] = frozenset()) -> list[str]:
    """The output files a task names: paths under /app/output or /output, and backticked file names inside a section
    whose heading mentions outputs or deliverables (FX carry lists its 13 files in a "Required Output Files" table
    with bare names, which the path pattern alone missed)."""
    names = {n for n in OUTPUT_PATH.findall(instruction) if "<" not in n and "*" not in n}
    level = None
    for line in instruction.splitlines():
        heading = OUTPUT_HEADING.match(line)
        if heading:
            depth, title = len(heading.group(1)), heading.group(2).lower()
            if re.search(r"\boutputs?\b|deliverable", title) and not re.search(r"\binputs?\b", title):
                level = depth
            elif level is not None and depth <= level:
                level = None
            continue
        if level is not None:
            names.update(FILE_NAME.findall(line))
    kept = set()
    for name in names:
        if name.startswith("/") and not name.startswith(("/app/output/", "/output/")):
            continue  # a path elsewhere (an input under /app/data) is not an output
        base = name.split("/")[-1]
        if base not in SCORER_FILES and base not in inputs:  # an input file mentioned in an output section
            kept.add(base)
    return sorted(kept)


def output_problems(out: pathlib.Path, instruction: str, inputs: frozenset[str] = frozenset()) -> list[str]:
    """Plain facts that would fail the outputs before any number is judged: a file the task names under /app/output
    or /output that is missing, a JSON/CSV/Parquet file that does not open or is empty, NaN or infinite values, empty
    objects, nulls or empty strings, and the platform's limits (256 files, 64 MiB, no symbolic links). An empty list
    is not reported: it can be a correct result."""
    import json

    problems: list[str] = []
    files = [p for p in out.rglob("*") if (p.is_file() or p.is_symlink()) and p.name not in SCORER_FILES]
    named = named_outputs(instruction, inputs)
    missing = [name for name in named if not (out / name).exists()]
    if missing:  # one line, so a task with many files shows all of them
        problems.append(f"{len(missing)} of {len(named)} files named in the task are not saved yet: "
                        f"{', '.join(missing)}")
    if len(files) > 256:
        problems.append(f"{len(files)} files saved; the limit is 256")
    for path in files:
        if path.is_symlink():
            problems.append(f"{path.name} is a symbolic link (refused by the platform)")
            continue
        try:
            if path.stat().st_size == 0:
                problems.append(f"{path.name} is empty")
            elif path.suffix == ".json":
                found: list[str] = []
                _bad_numbers(json.loads(path.read_text(encoding="utf-8")), "", found)
                problems += [f"{path.name}: {f}" for f in found[:3]]
            elif path.suffix == ".csv":
                import pandas as pd

                frame = pd.read_csv(path)
                if frame.empty:
                    problems.append(f"{path.name} has a header but no rows")
                numeric = frame.select_dtypes("number")
                bad = numeric.columns[(~numeric.apply(lambda c: c.map(lambda v: v == v and abs(v) != float("inf")))
                                       .all())].tolist()
                if bad:
                    problems.append(f"{path.name}: NaN or infinite values in column(s) {', '.join(map(str, bad[:5]))}")
            elif path.suffix == ".parquet":
                import pyarrow.parquet as pq

                pq.read_metadata(path)
        except Exception as exc:
            problems.append(f"{path.name} does not open: {type(exc).__name__}: {str(exc)[:120]}")
    return problems[:8]


def output_state(out: pathlib.Path) -> tuple:
    """A cheap fingerprint of the output folder (names, sizes, modification times)."""
    try:
        return tuple(sorted((str(p.relative_to(out)), p.stat().st_size, p.stat().st_mtime_ns)
                            for p in out.rglob("*") if p.is_file() and p.name not in SCORER_FILES))
    except OSError:
        return ()
