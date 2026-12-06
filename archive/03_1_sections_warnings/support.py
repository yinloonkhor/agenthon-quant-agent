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
    text = (f"\n\n# Library versions\nProbed in this image: Python {sys.version.split()[0]}, " + ", ".join(versions) + ". "
            "These are the versions: do not spend a request checking them or the environment."
            "")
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
    """The task's input files (not the instruction, the card or the checks), in a stable order."""
    files = []
    for path in sorted(task_dir.rglob("*")):
        rel = path.relative_to(task_dir)
        if not path.is_file() or path.name in SKIP_NAMES or SKIP_DIRS & set(rel.parts):
            continue
        if path.name != "instruction.md":
            files.append(path)
    return files


def describe_inputs(task_dir: pathlib.Path) -> str:
    """Each input file by its full path (Super read /app/data/... from the task text and lost two requests), with a
    short preview."""
    lines: list[str] = []
    budget = PREVIEW_TOTAL
    attrs = pandas_attr_names()
    for path in input_files(task_dir):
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


def skill_helper_groups() -> dict[str, list[str]]:
    """The helper groups each skill names in its `helpers:` header line, by skill name."""
    links = {}
    for skill_dir in sorted(p for p in SKILLS_DIR.glob("*") if (p / "SKILL.md").is_file()):
        meta, _ = parse_skill(skill_dir)
        groups = [g.strip() for g in meta.get("helpers", "").split(",") if g.strip()]
        if groups:
            links[meta.get("name", skill_dir.name)] = groups
    return links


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
