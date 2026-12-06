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
            "These are the versions: do not spend a step checking them or the environment.")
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


NOINDEX_OPEN, NOINDEX_CLOSE = "<!-- noindex -->", "<!-- /noindex -->"


def shown(text: str) -> str:
    """4_12: a skill's text as the model sees it (the noindex marker lines removed, their content kept)."""
    return "\n".join(line for line in text.split("\n") if line.strip() not in (NOINDEX_OPEN, NOINDEX_CLOSE))


def indexed(text: str) -> str:
    """4_12: a skill's text for retrieval: noindex blocks left out, so paragraphs added later do not change which
    skill BM25 picks."""
    out, skip = [], False
    for line in text.split("\n"):
        if line.strip() == NOINDEX_OPEN:
            skip = True
        elif line.strip() == NOINDEX_CLOSE:
            skip = False
        elif not skip:
            out.append(line)
    return "\n".join(out)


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
# (Ported from agent version 3_6.)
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
    with bare names, which the path pattern alone missed). 4_1: in the order of their first mention in the task, so
    the notes can say which file to save first (the task usually lists them in the order they are computed)."""
    found = [(m.start(), m.group(1)) for m in OUTPUT_PATH.finditer(instruction)
             if "<" not in m.group(1) and "*" not in m.group(1)]
    level, offset = None, 0
    for line in instruction.splitlines(keepends=True):
        heading = OUTPUT_HEADING.match(line.rstrip("\r\n"))
        if heading:
            depth, title = len(heading.group(1)), heading.group(2).lower()
            if re.search(r"\boutputs?\b|deliverable", title) and not re.search(r"\binputs?\b", title):
                level = depth if level is None or depth < level else level
            elif level is not None and depth <= level:
                level = None
            if level is not None:  # 4_3: names in the headings themselves ("### File 1: `approximations.csv`",
                # "### Output: `true_values.json`"); 4 of 12 train tasks name their outputs only there
                found += [(offset + m.start(), m.group(1)) for m in FILE_NAME.finditer(line)]
        elif level is not None:
            found += [(offset + m.start(), m.group(1)) for m in FILE_NAME.finditer(line)]
        offset += len(line)
    kept: list[str] = []
    for _, name in sorted(found, key=lambda pair: pair[0]):
        if name.startswith("/") and not name.startswith(("/app/output/", "/output/")):
            continue  # a path elsewhere (an input under /app/data) is not an output
        base = name.split("/")[-1]
        if base not in SCORER_FILES and base not in inputs and base not in kept:  # inputs named in an output section
            kept.append(base)
    return kept


# --- 4_1: saved JSON vs the task's own JSON example (ported from agent version 03_1, the reviewed versions where list
# placeholders become []). A train run saved keys "1.0" where the task's example had "1", and failed. Key names and
# types are compared; values never are.
JSON_BLOCK = re.compile(r"```json\s*\n(.*?)```", re.S)
JSON_NAME = re.compile(r"(?<![\w.\-])([A-Za-z0-9_.\-/]*[A-Za-z0-9_\-]\.json)\b")
EXAMPLE_NAME_LINES = 8  # an example belongs to the last .json name in the lines just before it
WILD_KEY = re.compile(r"<[^<>]+>|null")  # "<pair>" stands for any key; "..." as a key was read as "null"
STRUCTURE_PER_FILE = 3  # findings reported per file, as for the other output problems


def json_templates(instruction: str, inputs: frozenset[str] = frozenset()) -> list[tuple[str | None, dict]]:
    """The JSON examples of the task text (```json blocks), read leniently: <float>, <int>, ... stand for one value,
    "<NAME>" keys for any key, {...} and [...] for any content, a list placeholder such as <list of floats> for any
    list. Examples that still do not parse are skipped. Each comes with the output file it describes: the last .json
    name (not an input) in the few lines before it, or None."""
    import json

    templates = []
    previous = 0
    for match in JSON_BLOCK.finditer(instruction):
        before = "\n".join(instruction[previous:match.start()].splitlines()[-EXAMPLE_NAME_LINES:])
        previous = match.end()
        names = [n.split("/")[-1] for n in JSON_NAME.findall(before)]
        names = [n for n in names if n not in inputs and n not in SCORER_FILES]
        text = re.sub(r"//[^\n]*", "", match.group(1))
        text = re.sub(r"\{\s*\.\.\.\s*\}", "{}", text)
        text = re.sub(r"\[\s*\.\.\.\s*\]", "[]", text)
        text = re.sub(r",\s*\.\.\.(?=\s*[\]}])", "", text)
        text = re.sub(r"(?<![\"\w])<[^<>\"\n]{0,30}(?:object|dict|mapping|map)[^<>\"\n]{0,30}>(?![\"\w])", "{}",
                      text, flags=re.I)  # 4_16: an object placeholder means any object, not one value
        text = re.sub(r"(?<![\"\w])<[^<>\"\n]{0,30}(?:list|array|vector|matrix|series)[^<>\"\n]{0,30}>(?![\"\w])", "[]",
                      text, flags=re.I)  # a list placeholder means any list, not one value
        text = re.sub(r"(?<![\"\w])<[^<>\"\n]{1,40}>(?![\"\w])", "null", text)
        # 4_3: masked digits such as 0.0XXXXXX stand for one number (zero-coupon's example; it did not parse, so its
        # "1" keys were never compared with the "1.0" keys a train run saved and failed on)
        text = re.sub(r"(?<![\"\w.])-?\d*\.?\d*[Xx#]{2,}\w*(?![\"\w])", "0", text)
        text = re.sub(r"\.\.\.", "null", text)
        text = re.sub(r",(\s*[\]}])", r"\1", text)
        try:
            value = json.loads(text)
        except ValueError:
            continue
        if isinstance(value, dict) and value:
            templates.append((names[-1] if names else None, value))
    return templates


def _keys(keys) -> str:
    keys = list(keys)
    return ", ".join(repr(str(k)) for k in keys[:5]) + (f" (+{len(keys) - 5} more)" if len(keys) > 5 else "")


def _shape_problems(template, value, where: str, found: list) -> None:
    """Compare a saved value with the task's example: objects with their keys, lists, and single values. Saved keys
    the example lacks are named only next to keys it has that are missing (a renamed key, "1.0" for "1"): the
    examples often show only some keys, so extra keys alone are not a problem."""
    if len(found) >= 10:
        return
    if isinstance(template, dict):
        if not template:  # any object ({...} or <object> in the example): only the type is checked (4_16)
            if not isinstance(value, dict):
                found.append(f"{where} should be an object (as in the task's example), not {type(value).__name__}")
            return
        if not isinstance(value, dict):
            found.append(f"{where} should be an object (as in the task's example), not {type(value).__name__}")
            return
        wild = [key for key in template if WILD_KEY.fullmatch(key)]
        missing = [key for key in template if key not in wild and key not in value]
        if missing:
            extra = [] if wild else [key for key in value if key not in template]
            found.append(f"{where}: key(s) of the task's example missing: {_keys(missing)}"
                         + (f"; saved key(s) not in the example: {_keys(extra)} (use the example's key names)"
                            if extra else ""))
        for key, inner in template.items():
            if key not in wild and key in value:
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
    elif isinstance(template, (int, float)) and not isinstance(template, bool) and isinstance(value, str):
        found.append(f"{where} is text ({value[:20]!r}) where the task's example has a number")


def json_structure(name: str, data, templates: list[tuple[str | None, dict]]) -> list[str]:
    """Findings for one saved JSON file: compared with the example the task gives for this file name, or else with
    an unnamed example that shares at least half its keys (03_1's rule; an FX run saved cip_deviations_bps per pair
    and tenor where the task shows one number per pair). At most STRUCTURE_PER_FILE."""
    own = [t for n, t in templates if n == name]
    found: list[str] = []
    if own:
        best = max(own, key=lambda t: len(set(t) & set(data)) if isinstance(data, dict) else 0)
    else:
        loose = [t for n, t in templates if n is None]
        if not loose or not isinstance(data, dict):
            return []
        best = max(loose, key=lambda t: len(set(t) & set(data)))
        if len(set(best) & set(data)) * 2 < len([k for k in best if not WILD_KEY.fullmatch(k)]):
            return []  # this file is not the one the example describes
    _shape_problems(best, data, name, found)
    return found[:STRUCTURE_PER_FILE]


def structure_problems(out: pathlib.Path, instruction: str, inputs: frozenset[str] = frozenset()) -> list[str]:
    """The structure findings for every saved JSON file (output_problems reports them with its other checks)."""
    import json

    templates = json_templates(instruction, inputs)
    found: list[str] = []
    for path in sorted(out.rglob("*.json")) if templates else []:
        if path.name in SCORER_FILES or path.is_symlink():
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue  # output_problems reports files that do not open
        found += json_structure(path.name, data, templates)
    return found


def output_problems(out: pathlib.Path, instruction: str, inputs: frozenset[str] = frozenset()) -> list[str]:
    """Plain facts that would fail the outputs before any number is judged: a file the task names under /app/output
    or /output that is missing, a JSON/CSV/Parquet file that does not open or is empty, NaN or infinite values, empty
    objects, nulls or empty strings, a JSON file whose key names or types differ from the task's example (4_1), and
    the platform's limits (256 files, 64 MiB, no symbolic links). An empty list is not reported: it can be a correct
    result."""
    import json

    problems: list[str] = []
    files = [p for p in out.rglob("*") if (p.is_file() or p.is_symlink()) and p.name not in SCORER_FILES]
    named = named_outputs(instruction, inputs)
    templates = json_templates(instruction, inputs)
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
                data = json.loads(path.read_text(encoding="utf-8"))
                _bad_numbers(data, "", found)
                problems += [f"{path.name}: {f} (fine only where the task asks for it)" for f in found[:3]]
                problems += json_structure(path.name, data, templates) if templates else []
            elif path.suffix == ".csv":
                import pandas as pd

                frame = pd.read_csv(path)
                if frame.empty:
                    problems.append(f"{path.name} has a header but no rows")
                # 4_3: only a column with no usable value in any row. Tasks often require NaN or empty cells in
                # some rows (CIR: market_yield NaN where no market yield; SMA: pnl empty on BUY rows), and the old
                # any-NaN note sent 04 after them for about 20 requests on three units that already passed.
                usable = frame.apply(lambda c: c.map(lambda v: isinstance(v, str) and v.strip() != ""
                                                     or (isinstance(v, (int, float)) and v == v
                                                         and abs(v) != float("inf"))))
                bad = frame.columns[~usable.any()].tolist() if not frame.empty else []
                if bad:
                    problems.append(f"{path.name}: column(s) {', '.join(map(str, bad[:5]))} have no value in any "
                                    "row (all NaN, infinite or empty)")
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
