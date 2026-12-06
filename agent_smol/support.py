"""Task-side helpers for the smolagents agent: input previews, offline skills, environment facts and canary safety.

Copied from the archived first agent (archive/01_opencode_style_agent/agent.py), where they were tested; this module
does not import that agent.
"""
from __future__ import annotations

import ast  # 7_18: module level (the lints below used it without an import: 'name ast is not defined' in ~60% of runs since 7_9)
import csv
import math
import os
import pathlib
import re
import statistics
import sys


def log(msg: str) -> None:
    print(f"[smol] {msg}", file=sys.stderr, flush=True)


SKIP_NAMES = {"card.toml", "manifest.json"}  # card.toml carries the canary: never show it to the model
SKIP_DIRS = {"checks", "__pycache__"}
PREVIEW_CHARS = 1200
PREVIEW_TOTAL = 24000  # 6_5: was 10000; profiles, key trees and templates need room
PREVIEW_JSON_CHARS = 3000  # a JSON input shown whole up to this
PREVIEW_SCRIPT_CHARS = 12000  # a provided script or template shown whole up to this
PREVIEW_FILE_CHARS = 4000  # any other preview cut to this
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


def _table_profile(df) -> str:
    """6_5: rows, and per column its dtype, missing count, numeric/date range or (<= 20) distinct text values."""
    import pandas as pd

    parts = [f"rows={len(df)}, columns={df.shape[1]}"]
    for col in list(df.columns)[:40]:
        s = df[col]
        miss = int(s.isna().sum())
        desc = f"{col}: {s.dtype}" + (f", {miss} missing" if miss else "")
        if pd.api.types.is_numeric_dtype(s) and s.notna().any():
            desc += f", min {s.min():.6g}, max {s.max():.6g}"
        elif s.notna().any():
            vals = s.dropna().astype(str)
            uniq = vals.unique()
            if len(uniq) <= 20:
                desc += f", values {', '.join(sorted(uniq)[:20])}"
            else:
                desc += f", {len(uniq)} distinct, first {vals.iloc[0]!r}, last {vals.iloc[-1]!r}"
        parts.append(desc)
    return "\n".join(parts)


def _json_tree(value, depth: int = 0, max_depth: int = 3) -> list[str]:
    pad = "  " * depth
    if isinstance(value, dict):
        out = []
        for i, (k, v) in enumerate(value.items()):
            if i >= 30:
                out.append(f"{pad}... {len(value) - 30} more keys")
                break
            kind = type(v).__name__ + (f"[{len(v)}]" if isinstance(v, (list, dict)) else "")
            short = "" if isinstance(v, (dict, list)) else f" = {str(v)[:40]}"
            out.append(f"{pad}{k}: {kind}{short}")
            if isinstance(v, (dict, list)) and depth < max_depth:
                out += _json_tree(v, depth + 1, max_depth)
        return out
    if isinstance(value, list) and value:
        return [f"{pad}[0]: {type(value[0]).__name__}"] + (
            _json_tree(value[0], depth + 1, max_depth) if isinstance(value[0], (dict, list)) and depth < max_depth
            else [])
    return []


def preview(path: pathlib.Path) -> str:
    """The input preview: a table's head plus a profile (rows, dtypes, ranges, small value sets); a JSON file whole
    when short, else its key tree; an Excel file's sheets (shape, first rows); a script or template whole (up to
    PREVIEW_SCRIPT_CHARS); a zip's member list; an html file's text. 6_5: inspecting inputs the preview did not show
    took 106 of 425 requests in the runs that ran out (xlsx, .py templates, zips, html, row counts, unique values)."""
    import json

    suffix = path.suffix.lower()
    try:
        if suffix in (".parquet", ".pqt"):
            import pandas as pd

            df = pd.read_parquet(path)
            return f"parquet\nhead:\n{df.head(5).to_string()}\nprofile:\n{_table_profile(df)}"
        if suffix in (".csv", ".tsv"):
            import pandas as pd

            head = path.read_text(encoding="utf-8", errors="replace")[:PREVIEW_CHARS]
            try:
                df = pd.read_csv(path, sep="\t" if suffix == ".tsv" else ",", nrows=200000, low_memory=False)
                return head + "\nprofile:\n" + _table_profile(df)
            except Exception:
                return head
        if suffix == ".json":
            text = path.read_text(encoding="utf-8", errors="replace")
            if len(text) <= PREVIEW_JSON_CHARS:
                return text
            try:
                return "JSON key tree (types, lengths):\n" + "\n".join(_json_tree(json.loads(text)))
            except Exception:
                return text[:PREVIEW_CHARS]
        if suffix in (".xlsx", ".xlsm", ".xls"):
            import pandas as pd

            sheets = pd.read_excel(path, sheet_name=None, header=None, nrows=15)
            full = pd.ExcelFile(path)
            out = []
            for name, df in list(sheets.items())[:6]:
                rows = full.book[name].max_row if hasattr(full, "book") and hasattr(full.book, "__getitem__") else "?"
                body = df.dropna(how="all").dropna(axis=1, how="all").head(10)
                body = body.apply(lambda col: col.map(lambda v: str(v)[:24] if pd.notna(v) else ""))
                out.append(f"sheet {name!r} (about {rows} rows), first non-empty rows without a header (row numbers "
                           f"are 0-based file rows):\n{body.to_string()}")
            return "\n".join(out)
        if suffix in (".py", ".sh", ".r", ".sql"):
            return path.read_text(encoding="utf-8", errors="replace")[:PREVIEW_SCRIPT_CHARS]
        if suffix == ".zip":
            import zipfile

            with zipfile.ZipFile(path) as z:
                names = z.infolist()
            return "zip members:\n" + "\n".join(f"{i.filename} ({i.file_size} bytes)" for i in names[:40]) + (
                f"\n... {len(names) - 40} more" if len(names) > 40 else "")
        if suffix in (".html", ".htm"):
            text = path.read_text(encoding="utf-8", errors="replace")
            plain = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", re.sub(r"(?is)<(script|style).*?</\1>", " ", text)))
            return "html text: " + plain.strip()[:PREVIEW_CHARS]
        if suffix in {".txt", ".md", ".toml", ".yaml", ".yml"}:
            return path.read_text(encoding="utf-8", errors="replace")[:PREVIEW_CHARS]
    except Exception as exc:  # preview is best effort
        return f"(preview failed: {exc})"
    return "(binary or unknown format)"


def real_input_paths(instruction: str, task_dir: pathlib.Path) -> str:
    """6_5: the task text with /app/data/<name> (and /app/<name>) written as the real input path wherever that file
    exists among the inputs (~13 requests in the runs that ran out went to FileNotFoundError on /app/data)."""
    names = {p.name: p for p in input_files(pathlib.Path(task_dir), record=False)}

    def swap(m):
        rel = m.group(2)
        target = names.get(pathlib.PurePosixPath(rel).name)
        return target.as_posix() if target is not None else m.group(0)

    return re.sub(r"(/app/(?:data/|environment/data/)?)([\w.\-/]+\.\w+)", swap, instruction)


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


def input_files(task_dir: pathlib.Path, record: bool = True) -> list[pathlib.Path]:
    """The task's input files (not the instruction, the card or the grader's files). 5_2: the folder is remembered
    (record) so the output audit can read the inputs without a change to solve.py's call."""
    global _TASK_DIR
    if record:
        _TASK_DIR = pathlib.Path(task_dir)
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
            cap = PREVIEW_SCRIPT_CHARS if path.suffix.lower() in (".py", ".sh", ".r", ".sql") else PREVIEW_FILE_CHARS
            snippet = scrub(preview(path))[:min(cap, budget)]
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
_OUT_EXT = r"\.(?:json|csv|parquet|png|txt|html|npy|npz|pkl|xlsx)"
BARE_FILE_NAME = re.compile(r"(?<![\w/`.])([A-Za-z0-9_\-]+" + _OUT_EXT + r")(?![\w`])")  # in an output-section heading
BOLD_FILE_NAME = re.compile(r"\*\*([A-Za-z0-9_\-]+" + _OUT_EXT + r")\*\*")  # in an output section's lines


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
                # 5_7: bare file names in the heading ("### parity_check.csv", "### File 1: calibration.json",
                # "### 2. baw_prices.csv"): 7 tasks named their outputs only so, and no output check ran on them
                found += [(offset + m.start(1), m.group(1)) for m in BARE_FILE_NAME.finditer(line)]
        elif level is not None:
            found += [(offset + m.start(), m.group(1)) for m in FILE_NAME.finditer(line)]
            found += [(offset + m.start(1), m.group(1)) for m in BOLD_FILE_NAME.finditer(line)]  # 5_7: **name.csv**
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
NUMBER_PLACEHOLDER = r"(?:float|int|integer|number|numeric|double|decimal)\b"
QUOTED_NUMBER = re.compile(r"<\s*" + NUMBER_PLACEHOLDER + r"[^<>]{0,30}>$", re.I)  # "<float>" in quotes (crypto)
NUMERIC_TEXT = re.compile(r"\s*[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?\s*$")


# 6_11: bare type words as values ("portfolio_return": float, [float x 12]) outside JSON strings (t1-brinson-sector-
# attribution, full68_v6_8_r1: the example did not parse, so sector_allocation saved without its CASH key went
# unreported)
BARE_TYPE = re.compile(r"(?<![\w\"<])(float|int|integer|number|double|decimal|str|string|bool|boolean)(?![\w\">])")
JSON_STRING = re.compile(r'"(?:[^"\\\n]|\\.)*"')


def _bare_types(text: str) -> str:
    def plain(segment: str) -> str:
        segment = BARE_TYPE.sub(lambda m: '""' if m.group(1).startswith("str") else
                                "true" if m.group(1).startswith("bool") else "0", segment)
        return re.sub(r'(0|""|true)\s*[x×*]\s*\d+\b', r"\1", segment)  # [float x 12]: one value stands for all

    parts, last = [], 0
    for m in JSON_STRING.finditer(text):
        parts += [plain(text[last:m.start()]), m.group(0)]
        last = m.end()
    return "".join(parts) + plain(text[last:])


def json_templates(instruction: str, inputs: frozenset[str] = frozenset()) -> list[tuple[str | None, dict]]:
    """The JSON examples of the task text (```json blocks), read leniently: <float>, <int>, ... stand for one value,
    "<NAME>" keys for any key, {...} and [...] for any content, a list placeholder such as <list of floats> for any
    list. Examples that still do not parse are skipped. Each comes with the output file it describes: the last .json
    name (not an input) in the few lines before it, or None."""
    templates = []
    previous = 0
    for match in JSON_BLOCK.finditer(instruction):
        before = "\n".join(instruction[previous:match.start()].splitlines()[-EXAMPLE_NAME_LINES:])
        previous = match.end()
        names = [n.split("/")[-1] for n in JSON_NAME.findall(before)]
        names = [n for n in names if n not in inputs and n not in SCORER_FILES]
        value = _lenient_json(match.group(1))
        if isinstance(value, dict) and value:
            templates.append((names[-1] if names else None, value))
    return templates


def _lenient_json(body: str):
    """One ```json example read leniently (see json_templates); None when it still does not parse."""
    import json

    text = re.sub(r"//[^\n]*", "", body)
    text = re.sub(r"\{\s*\.\.\.\s*\}", "{}", text)
    text = re.sub(r"\[\s*\.\.\.\s*\]", "[]", text)
    text = re.sub(r",\s*\.\.\.(?=\s*[\]}])", "", text)
    text = re.sub(r"(?<![\"\w])<[^<>\"\n]{0,30}(?:object|dict|mapping|map)[^<>\"\n]{0,30}>(?![\"\w])", "{}",
                  text, flags=re.I)  # 4_16: an object placeholder means any object, not one value
    text = re.sub(r"(?<![\"\w])<[^<>\"\n]{0,30}(?:list|array|vector|matrix|series)[^<>\"\n]{0,30}>(?![\"\w])", "[]",
                  text, flags=re.I)  # a list placeholder means any list, not one value
    # 5_1: a number placeholder (<float>, <int>) stands for a number, so a saved "2190" (text) is reported
    text = re.sub(r"(?<![\"\w])<\s*" + NUMBER_PLACEHOLDER + r"[^<>\"\n]{0,30}>(?![\"\w])", "0", text, flags=re.I)
    text = re.sub(r"(?<![\"\w])<[^<>\"\n]{1,40}>(?![\"\w])", "null", text)
    # 4_3: masked digits such as 0.0XXXXXX stand for one number (zero-coupon's example; it did not parse, so its
    # "1" keys were never compared with the "1.0" keys a train run saved and failed on)
    text = re.sub(r"(?<![\"\w.])-?\d*\.?\d*[Xx#]{2,}\w*(?![\"\w])", "0", text)
    text = _bare_types(text)
    text = re.sub(r",\s*(?:\.\.\.|…)\s*,", ",", text)  # 6_11: "XLF": float, ..., "CASH": float
    text = re.sub(r"\.\.\.", "null", text)
    text = re.sub(r",(\s*[\]}])", r"\1", text)
    try:
        return json.loads(text)
    except ValueError:
        return None


def _keys(keys) -> str:
    keys = list(keys)
    return ", ".join(repr(str(k)) for k in keys[:5]) + (f" (+{len(keys) - 5} more)" if len(keys) > 5 else "")


# 5_11: 3 or more of the example's keys missing holds final_answer once (t1-lob-pc-signal, b5_v5_11_r1: the index0..30
# keys were never saved and it finished with 18 requests left); one missing key can be a schematic name ("name").
MISSING_HOLD_MIN = 3
MISSING_KEYS_HOLD = "; save every key the example shows"
# 6_11: fewer missing keys hold too when the task's text names the key outside its examples (t1-brinson-sector-
# attribution, full68_v6_8_r1: sector_allocation saved without CASH, which the example lists and the text names:
# "with ... CASH appearing only in allocation"). A schematic key ("name", "value") is not taken from plain words.
NAMED_KEY_HOLD = "; the task's text names {keys} as well — include it"
CODE_FENCE = re.compile(r"```.*?```", re.S)


def _named_in_prose(key: str, prose: str) -> bool:
    if not prose or len(key) < 2:
        return False
    text = CODE_FENCE.sub(" ", prose)
    if f"`{key}`" in text:
        return True
    if re.fullmatch(r"[a-z]+", key):  # a plain lowercase word: only in backticks
        return False
    return re.search(r"(?<![\w`\"'.\-])" + re.escape(key) + r"(?![\w`\"'\-])", text) is not None


def _shape_problems(template, value, where: str, found: list, prose: str = "") -> None:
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
            named = [key for key in missing if _named_in_prose(key, prose)] if len(missing) < MISSING_HOLD_MIN else []
            found.append(f"{where}: key(s) of the task's example missing: {_keys(missing)}"
                         + (f"; saved key(s) not in the example: {_keys(extra)} (use the example's key names)"
                            if extra else "")
                         + (MISSING_KEYS_HOLD if len(missing) >= MISSING_HOLD_MIN else "")
                         + (NAMED_KEY_HOLD.format(keys=_keys(named)) if named else ""))
        for key, inner in template.items():
            if key not in wild and key in value:
                _shape_problems(inner, value[key], f"{where}.{key}", found, prose)
        if wild:
            for key, inner in value.items():
                if key not in template:
                    _shape_problems(template[wild[0]], inner, f"{where}.{key}", found, prose)
    elif isinstance(template, list):
        if not isinstance(value, list):
            found.append(f"{where} should be a list (as in the task's example), not {type(value).__name__}")
        elif template and value:
            _shape_problems(template[0], value[0], f"{where}[0]", found, prose)
    elif isinstance(value, (dict, list)):
        found.append(f"{where} should be a single value (as in the task's example), not "
                     f"{'an object' if isinstance(value, dict) else 'a list'}")
    elif isinstance(template, (int, float)) and not isinstance(template, bool) and isinstance(value, str):
        found.append(f"{where} is text ({value[:20]!r}) where the task's example has a number")
    elif isinstance(template, str) and QUOTED_NUMBER.match(template) and isinstance(value, str) \
            and NUMERIC_TEXT.match(value):  # 5_1: the example writes the placeholder in quotes; a number is meant
        found.append(f"{where} is text ({value[:20]!r}) where the task's example has a number")


def json_structure(name: str, data, templates: list[tuple[str | None, dict]], only_json: bool = False,
                   prose: str = "") -> list[str]:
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
        # 5_11: when the task names one JSON output, its unnamed example describes that file (t1-lob-pc-signal,
        # b5_v5_11_r1: the example sat 14 lines below the results.json heading, the saved file had 10 of its 30 keys
        # and the missing index0..index30 keys went unreported)
        if not only_json and len(set(best) & set(data)) * 2 < len([k for k in best if not WILD_KEY.fullmatch(k)]):
            return []  # this file is not the one the example describes
    _shape_problems(best, data, name, found, prose)
    return found[:STRUCTURE_PER_FILE]


def structure_problems(out: pathlib.Path, instruction: str, inputs: frozenset[str] = frozenset()) -> list[str]:
    """The structure findings for every saved JSON file (output_problems reports them with its other checks)."""
    import json

    templates = json_templates(instruction, inputs)
    json_outputs = [n for n in named_outputs(instruction, inputs) if n.lower().endswith(".json")] if templates else []
    found: list[str] = []
    for path in sorted(out.rglob("*.json")) if templates else []:
        if path.name in SCORER_FILES or path.is_symlink():
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue  # output_problems reports files that do not open
        found += json_structure(path.name, data, templates, only_json=json_outputs == [path.name],
                               prose=instruction)
    return found


# --- 5_1: spec audit. Checks of the saved files against what the task text states unambiguously: the exact CSV
# header, JSON keys built from a stated template (var_{level}_{method}), numbers saved as text, a summary value left at
# 0/null where a saved CSV has the same quantity, and a negative value where the task clamps at zero. Real misses of
# 05: a header with bid_call for call_bid, gordy GA = 0 in summary.json, VaR -0.01 where the task says "clamp to
# zero", var_990 keys for 0.99 and missing garch_evt keys. Each finding holds final_answer once (holds_finish).
FILE_MENTION = re.compile(r"(?<![\w.\-])(?:/?[\w.\-]+/)*([A-Za-z0-9_\-][A-Za-z0-9_.\-]*\.(?:csv|json|parquet|pqt|"
                          r"txt|md|png|html|npy|npz|pkl|xlsx|toml))\b")
COLUMN_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_.%\-]*$")
SPEC_PER_FILE = 3
COLUMN_LIST = re.compile(r"(?i)\bcolumns?\b[^\n`.:]{0,40}:[ \t]*\n?[ \t]*((?:`[^`\n]+`(?:[ \t]*,[ \t]*\n?[ \t]*"
                         r"(?:(?:\.\.\.|…)[ \t]*,[ \t]*\n?[ \t]*)?|[ \t]*,?[ \t]+and[ \t]+\n?[ \t]*))+`[^`\n]+`)")
INLINE_COLUMNS = re.compile(r"\bColumns?\s*:\s*((?:`[A-Za-z_][\w.%\-]*`(?:\s*\([^()\n]*\))?\s*,\s*)+"
                            r"`[A-Za-z_][\w.%\-]*`)")
FIRST_COLUMN = re.compile(r"\bfirst\s+column(?:\s+header)?\s+(?:is|named|called|should\s+be|must\s+be)\s+"
                          r"`([A-Za-z_][\w.%\-]*)`", re.I)


def _attribution(instruction: str, outputs: list[str]) -> tuple[list[int], list[str | None]]:
    """For each line start, the output file whose description the line belongs to: the last file named in a heading
    or a line (None when that file is not an output: an input's columns are never taken for an output's), until a
    heading at the same or a higher level that names no file."""
    starts, owners = [], []
    current, depth_set, offset = None, None, 0
    for line in instruction.splitlines(keepends=True):
        stripped = line.rstrip("\r\n")
        heading = OUTPUT_HEADING.match(stripped)
        names = [m.group(1) for m in FILE_MENTION.finditer(stripped)]
        if heading:
            depth = len(heading.group(1))
            if names:
                current, depth_set = (names[-1] if names[-1] in outputs else None), depth
            elif depth_set is None or depth <= depth_set:
                current, depth_set = None, None
        elif names:
            current = names[-1] if names[-1] in outputs else None
        starts.append(offset)
        owners.append(current)
        offset += len(line)
    return starts, owners


def _owner(at: int, starts: list[int], owners: list[str | None]) -> str | None:
    import bisect

    i = bisect.bisect_right(starts, at) - 1
    return owners[i] if i >= 0 else None


def _lead_in(instruction: str, at: int) -> str:
    """The paragraph that introduces the text at `at`: its own paragraph up to `at`, or the paragraph before when
    `at` starts a paragraph (a header in its own block after "Header and column order must be exact:")."""
    paragraphs = re.split(r"\n[ \t]*\n", instruction[:at])
    own = paragraphs[-1]
    if not own.strip() and len(paragraphs) > 1:
        own = paragraphs[-2]
    return own[-400:]


def _columns(text: str) -> list[str] | None:
    cols = [c.strip() for c in text.replace("\n", " ").split(",")]
    return cols if len(cols) >= 2 and all(COLUMN_NAME.match(c) for c in cols) else None


def csv_header_specs(instruction: str, inputs: frozenset[str] = frozenset()) -> dict[str, tuple[list[str], str]]:
    """The header the task gives for each named output CSV, with how strictly: "order" (header and order must be
    exact), "exact" (exactly these columns) or "subset" (columns listed: only missing ones are reported). Forms:
    a code span `a,b,c` alone on its line or after "Columns:", a ```text block of names, a bullet list of `name`
    lines, "Columns (in this order): `a`, `b`", and a table whose first column is headed "Column". Only where the
    introducing paragraph speaks of columns or a header."""
    outputs = [n for n in named_outputs(instruction, inputs) if n.endswith(".csv")]
    if not outputs:
        return {}
    starts, owners = _attribution(instruction, outputs)
    found: list[tuple[int, list[str], str]] = []  # (offset, columns, context)
    fences = re.compile(r"```.*?```", re.S)  # blanked (same length) so inline spans pair up after a ```json block
    inline = fences.sub(lambda f: " " * len(f.group(0)), instruction)
    for m in re.finditer(r"`([^`]*)`", inline):  # every span, so a short one (`Z`) does not shift the pairing
        content = m.group(1)
        if "," not in content or len(content) > 3000 or content.count("\n") > 3 or "\n\n" in content:
            continue
        cols = _columns(content)
        if cols is None:
            continue
        line_start = instruction.rfind("\n", 0, m.start()) + 1
        before = instruction[line_start:m.start()].strip()
        line_end = instruction.find("\n", m.end())
        after = instruction[m.end():line_end if line_end >= 0 else len(instruction)].strip()
        listed = bool(re.search(r"\bcolumns?\b[^:`]*:$", before, re.I))
        # 6_2: "Columns: `date, year, ...`. Sorted by date." (t1-cme-hdd-option-pricing, fix62_v6_2_r1: an extra
        # month column and another order went unreported; the sentence after the span hid the form)
        if (before and not before.endswith(":")) or (after not in ("", ".")
                                                     and not (listed and re.match(r"[.;]\s", after + " "))):
            continue
        found.append((m.start(), cols, _lead_in(instruction, m.start()) + " " + before
                      + (" exact" if listed else "")))  # a literal header line after "Columns:"
    for m in re.finditer(r"```([^\n`]*)\n(.*?)```", instruction, re.S):  # each fenced block whole
        lines = [ln.strip() for ln in m.group(2).splitlines() if ln.strip()]
        if m.group(1).strip().lower() not in ("", "text", "csv", "txt") or not lines \
                or any(not ln.endswith(",") for ln in lines[:-1]):
            continue  # a header with data rows, or not a header
        cols = _columns("".join(lines))
        if cols is not None:
            found.append((m.start(), cols, _lead_in(instruction, m.start())))
    # 6_11: an indented (Markdown code) line of names after a paragraph ending "with columns:" (t1-bollinger-backtest-
    # aapl, full68_v6_8_r1: trades.csv saved signal,date for the task's "    ticker,type,signal_date,exec_date,...")
    for m in re.finditer(r"(?m)^(?: {4,}|\t)([A-Za-z_][\w.%\-]*(?:[ \t]*,[ \t]*[A-Za-z_][\w.%\-]*)+)[ \t]*$", inline):
        lead = _lead_in(instruction, m.start())
        cols = _columns(m.group(1))
        if cols is None or not lead.rstrip().endswith(":") or instruction[:m.start()].rstrip(" \t")[-2:] != "\n\n":
            continue
        found.append((m.start(), cols, lead))
    for m in re.finditer(r"(?m)(?:^[ \t]*[-*][ \t]+`([A-Za-z_][\w.%\-]*)`[ \t]*\r?\n?){2,}", instruction):
        cols = re.findall(r"`([^`]+)`", m.group(0))
        found.append((m.start(), cols, _lead_in(instruction, m.start())))
    for m in re.finditer(r"(?im)^([^\n`]*\bcolumns?\b[^\n`]*:)[ \t]*((?:`[^`\n]+`[ \t]*,[ \t]*)+`[^`\n]+`)"
                         r"[ \t]*\.?[ \t]*$",
                         instruction):
        cols = re.findall(r"`([^`]+)`", m.group(2))
        if all(COLUMN_NAME.match(c) for c in cols):
            found.append((m.start(2), cols, m.group(1)))
    for m in re.finditer(r"(?m)(?:^[ \t]*\|.*\|[ \t]*\r?\n?){3,}", instruction):
        rows = [r.strip().strip("|").split("|") for r in m.group(0).strip().splitlines()]
        if not rows or "column" not in rows[0][0].lower():
            continue
        cols = [re.fullmatch(r"\s*`([^`]+)`\s*", r[0]) for r in rows[2:]]
        if len(cols) >= 2 and all(cols):
            found.append((m.start(), [c.group(1) for c in cols], "column table"))
    specs: dict[str, tuple[list[str], str]] = {}
    for at, cols, context in sorted(found, key=lambda f: f[0]):
        context = context.lower()
        name = _owner(at, starts, owners)
        if name is None or name in specs or not re.search(r"column|header", context):
            continue
        strict = "order" if "order" in context else "exact" if "exact" in context else "subset"
        specs[name] = (cols, strict)
    # 5_12: "Columns: `year`, `total_issuers`, ..., `CCC_defaults`. One row per cohort year." with one code span per
    # name, wrapped over lines and followed by text (t1-credit-migration-matrix, b3r_v5_9_r1: saved AAA for
    # AAA_defaults; no form above matched): the listed names are required columns, where no other form gives them
    for m in COLUMN_LIST.finditer(instruction):
        cols = re.findall(r"`([^`]+)`", m.group(1))
        if len(cols) < 2 or not all(COLUMN_NAME.match(c) for c in cols):
            continue
        name = _owner(m.start(), starts, owners)
        if name is not None and name not in specs:
            specs[name] = (cols, "subset")
    # 5_12: "Columns: `date`, `model` (a, b or c), `n_assets`, ..." with a short description after a name
    # (t1-residual-momentum, v4_12_train_r2: saved 15 extra control columns; no form above matched)
    for m in INLINE_COLUMNS.finditer(instruction):
        cols = re.findall(r"`([^`]+)`", re.sub(r"\([^()]*\)", "", m.group(1)))  # names, not their descriptions
        name = _owner(m.start(), starts, owners)
        if len(cols) >= 2 and name is not None and name not in specs:
            specs[name] = (cols, "subset")
    # 5_9: "First column header is `rating`" (credit migration matrices, 5_8: saved without index_label, header
    # ",AAA,..."): a required column, only where no other form gives the file's header
    for m in FIRST_COLUMN.finditer(instruction):
        name = _owner(m.start(), starts, owners)
        if name is not None and name not in specs:
            specs[name] = ([m.group(1)], "subset")
    return specs


def _header_problem(name: str, saved: list[str], cols: list[str], strict: str) -> str | None:
    def show(items) -> str:
        return ", ".join(repr(i) for i in items[:6]) + (f" (+{len(items) - 6} more)" if len(items) > 6 else "")

    missing = [c for c in cols if c not in saved]
    extra = [c for c in saved if c not in cols]
    if missing and (strict == "subset" or not extra):
        return f"{name}: header lacks the task's column(s) {show(missing)}"
    if strict == "subset" or saved == cols:
        return None
    if missing or extra:
        return (f"{name}: header differs from the task's: column(s) {show(missing) or 'none'} missing"
                + (f", {show(extra)} not in the task's header" if extra else "")
                + (" (an index column?)" if "" in extra or "Unnamed: 0" in extra else ""))
    if strict == "order":
        i = next(i for i, (a, b) in enumerate(zip(saved, cols)) if a != b)
        return (f"{name}: header differs from the task's: column {i + 1} is {saved[i]!r}, the task's is {cols[i]!r} "
                f"(the task fixes the header and its order: {','.join(cols)})")
    if len(saved) != len(set(saved)):
        return f"{name}: header differs from the task's: a column is repeated"
    return None


def header_problems(out: pathlib.Path, instruction: str, inputs: frozenset[str] = frozenset()) -> list[str]:
    import csv as csvmod

    found = []
    for name, (cols, strict) in csv_header_specs(instruction, inputs).items():
        path = out / name
        if not path.is_file():
            continue
        try:
            with path.open(encoding="utf-8-sig", newline="") as handle:
                saved = next(csvmod.reader(handle), [])
        except Exception:
            continue  # output_problems reports files that do not open
        problem = _header_problem(name, saved, cols, strict)
        if problem:
            found.append(problem)
    return found


EMPTY_OK = re.compile(r"header[- ]only|only (?:the |a )?header|(?:file|csv|table|it) (?:may|can|will) be empty|"
                      r"no data rows|zero rows|(?:may|can) have no rows|0 rows", re.I)


def empty_allowed(instruction: str, named: list[str]) -> set[str]:
    """The named files whose description in the task allows a header with no rows ("If there are no excluded days,
    write the file with header only")."""
    starts, owners = _attribution(instruction, named)
    lines = instruction.splitlines()
    return {owner for owner, line in zip(owners, lines) if owner and EMPTY_OK.search(line)}


# Key templates: names such as var_{level}_{method} in the task text (not LaTeX: \alpha_{n_k} is skipped).
KEY_TEMPLATE = re.compile(r"(?<![\\\w{}$])([a-z][a-z0-9]*(?:_(?:[a-z0-9]+|\{[a-z][a-z0-9]*\}))+)(?![\w{])")
LEVEL_NAMES = re.compile(r"level|conf|alpha|quantile|^q$|^p$|^cl$")
DROP_ZERO = re.compile(r"drop(?:s|ping)?\s+(?:the\s+)?(?:leading\s+)?[\"'`“]?0\.", re.I)
INTEGER_PERCENT = re.compile(r"integer\s+percent", re.I)


def _enumeration(instruction: str, name: str, others: list[str]) -> list[str] | None:
    """The values a placeholder takes when the task lists them: "each method (historical, normal, evt, garch_evt)".
    The text between the name and the list may not name another placeholder of the same template."""
    for m in re.finditer(r"(?<!\{)\b%s(?:s|es)?\b(?=((?:[^.()\n]|\n(?![ \t]*\n)){0,40})\(([^()]{1,300})\))"
                         % re.escape(name), instruction):  # within one paragraph (a list may wrap)
        if any(re.search(r"\b%s" % re.escape(o), m.group(1)) for o in others):
            continue
        items = [i.strip().strip("`'\"") for i in m.group(2).split(",")]
        if len(items) >= 2 and all(re.fullmatch(r"[a-z0-9_]+", i) for i in items):
            return items
    return None


def key_templates(instruction: str) -> list[tuple[str, re.Pattern, list[str], dict[str, list[str]]]]:
    """(template, regex over a saved key, placeholder names, the listed values per placeholder)."""
    templates, seen = [], set()
    for m in KEY_TEMPLATE.finditer(instruction):
        template = m.group(1)
        if "{" not in template or template in seen:
            continue
        seen.add(template)
        parts = re.split(r"(\{[a-z][a-z0-9]*\})", template)
        names = [p[1:-1] for p in parts if p.startswith("{")]
        if len(set(names)) != len(names):
            continue
        values = {n: v for n in names if (v := _enumeration(instruction, n, [o for o in names if o != n]))}
        pattern = ""
        for part in parts:
            if part.startswith("{"):
                n = part[1:-1]
                alts = sorted(values.get(n, []), key=len, reverse=True)
                pattern += f"(?P<{n}>{'|'.join(map(re.escape, alts))})" if alts else f"(?P<{n}>[A-Za-z0-9.]+)"
            else:
                pattern += re.escape(part)
        templates.append((template, re.compile(pattern + "$"), names, values))
    return templates


def _dicts(value, where: str = ""):
    if isinstance(value, dict):
        yield where, value
        for key, inner in value.items():
            yield from _dicts(inner, f"{where}.{key}" if where else str(key))
    elif isinstance(value, list):
        for i, inner in enumerate(value[:50]):
            yield from _dicts(inner, f"{where}[{i}]")


def template_problems(name: str, data, instruction: str, templates) -> list[str]:
    """Saved keys against the task's key templates: every combination of the listed values (and of the values the
    saved keys use for an unlisted placeholder) must be present; a level written against the task's stated form
    ("drop the 0.": 99 not 990) is named."""
    import itertools

    found = []
    drop_zero, percent = DROP_ZERO.search(instruction), INTEGER_PERCENT.search(instruction)
    for where, obj in _dicts(data):
        label = f"{name}{'.' + where if where else ''}"
        for template, pattern, names, values in templates:
            hits = [(key, m) for key in obj if (m := pattern.match(str(key)))]
            if not hits:
                continue
            for n in names:
                if values.get(n) or not LEVEL_NAMES.search(n):
                    continue
                for key, m in hits:
                    token = m.group(n)
                    if drop_zero and (not token.isdigit() or token.startswith("0") or token.endswith("0")):
                        found.append(f"{label}: key {key!r} writes the {n} as {token!r}; the task drops the '0.' "
                                     f"(0.99 -> 99, 0.995 -> 995), so it is never {token!r} (99 not 990)")
                        break
                    if percent and not drop_zero and (not token.isdigit() or token.startswith("0")):
                        found.append(f"{label}: key {key!r} writes the {n} as {token!r}; the task asks for an "
                                     "integer percent (99, not 0.99 or 0_99)")
                        break
            if not values:
                continue
            axes = [values.get(n) or sorted({m.group(n) for _, m in hits}) for n in names]
            have = {tuple(m.group(n) for n in names) for _, m in hits}
            want = []
            for combo in itertools.product(*axes):
                if combo not in have:
                    key = template
                    for n, v in zip(names, combo):
                        key = key.replace("{" + n + "}", v)
                    want.append(key)
            if want:
                listed = "; ".join(f"{n} is one of {', '.join(values[n])}" for n in names if n in values)
                found.append(f"{label}: keys of the form {template} missing: {_keys(want)} ({listed}, as the task "
                             "lists)")
    return found


# Clamp rules: "clamp to zero", "floored at 0", "non-negative", "report as a positive number", x = max(..., 0).
CLAMP = re.compile(r"clamp(?:ed|s)?\s+(?:it\s+)?(?:to|at)\s+(?:zero|0)\b|floor(?:ed|s)?\s+at\s+(?:zero|0)\b|"
                   r"\bnon-?negative\b|report(?:ed)?\s+(?:it\s+)?as\s+a\s+positive\s+number", re.I)
CLAMP_MAX = re.compile(r"(?<![\w\\])`?([a-z][a-z0-9_]*)`?\s*=\s*max\((?:[^()]|\([^()]*\))*,\s*0(?:\.0*)?\s*\)")


def clamp_terms(instruction: str) -> list[tuple[str, str]]:
    """(term, kind) for the quantities the task clamps at zero: kind "name" (a key or column with exactly that
    name) or "token" (an acronym such as VaR, matched to keys whose _-separated parts include var). The term is the
    code span or acronym that starts the bullet or paragraph stating the clamp, or the name before "= max(..., 0)"."""
    terms: list[tuple[str, str]] = []
    items = re.split(r"\n[ \t]*\n|\n(?=[ \t]*[-*][ \t]|[ \t]*\d+\.[ \t])", instruction)
    for item in items:
        if CLAMP.search(item):
            lead = re.match(r"\s*(?:[-*]|\d+\.)?\s*(?:\*\*)?(?:`([a-z][a-z0-9_]*)`|([A-Z][A-Za-z]*[A-Z][A-Za-z]*)\b)",
                            item)
            if lead and lead.group(1):
                terms.append((lead.group(1), "name"))
            elif lead and lead.group(2):
                terms.append((lead.group(2).lower(), "token"))
        terms += [(m.group(1), "name") for m in CLAMP_MAX.finditer(item)]
    return list(dict.fromkeys(terms))


def _leaves(value, where: str = "", parent: str = ""):
    """(path, name, value) for every single value; the name of {"value": x} is its parent's key."""
    if isinstance(value, dict):
        for key, inner in value.items():
            path = f"{where}.{key}" if where else str(key)
            if isinstance(inner, (dict, list)):
                yield from _leaves(inner, path, str(key))
            else:
                yield path, (parent if key == "value" and parent else str(key)), inner
    elif isinstance(value, list):
        for i, inner in enumerate(value[:200]):
            if isinstance(inner, (dict, list)):
                yield from _leaves(inner, f"{where}[{i}]", parent)


def _matches(term: str, kind: str, name: str) -> bool:
    return name == term if kind == "name" else term in name.lower().split("_")


def _is_number(v) -> bool:
    import math

    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def clamp_problems(jsons: dict, frames: dict, instruction: str) -> list[str]:
    found = []
    for term, kind in clamp_terms(instruction):
        shown = term if kind == "name" else term.upper()
        for fname, data in jsons.items():
            for path, name, value in _leaves(data):
                if _matches(term, kind, name) and _is_number(value) and value < 0:
                    found.append(f"{fname}: {path} is {value:.6g}, negative, but the task clamps {shown} at zero "
                                 "(non-negative)")
        for fname, frame in frames.items():
            for col in frame.columns:
                if _matches(term, kind, str(col)):
                    import pandas as pd

                    values = pd.to_numeric(frame[col], errors="coerce")
                    neg = int((values < 0).sum())
                    if neg:
                        found.append(f"{fname}: column {col} has {neg} negative value(s) (min {values.min():.6g}), "
                                     f"but the task clamps {shown} at zero (non-negative)")
    return found


LEVEL_COLUMN = re.compile(r"conf|level|alpha|quantile", re.I)


def placeholder_problems(jsons: dict, frames: dict) -> list[str]:
    """A JSON value exactly 0 or null whose quantity a saved CSV holds with a non-zero value: the column of that name
    when it has one value, or column `x` in the row whose confidence level matches the key's suffix (x_99 -> the
    row with 0.99)."""
    import pandas as pd

    found = []
    for fname, data in jsons.items():
        for path, name, value in _leaves(data):
            if not (value is None or (_is_number(value) and value == 0)):
                continue
            for cname, frame in frames.items():
                other = None
                if name in frame.columns:
                    vals = pd.to_numeric(frame[name], errors="coerce").dropna().unique()
                    if len(vals) == 1:
                        other = (float(vals[0]), name)
                elif (m := re.fullmatch(r"(.+)_(\d{2,4})", name)) and m.group(1) in frame.columns:
                    level_cols = [c for c in frame.columns if LEVEL_COLUMN.search(str(c))]
                    targets = {float("0." + m.group(2)), float(m.group(2))}
                    for lc in level_cols[:1]:
                        levels = pd.to_numeric(frame[lc], errors="coerce")
                        rows = frame[levels.apply(lambda v: any(abs(v - t) < 1e-9 for t in targets))]
                        vals = pd.to_numeric(rows[m.group(1)], errors="coerce").dropna()
                        if len(rows) == 1 and len(vals) == 1:
                            other = (float(vals.iloc[0]), f"{m.group(1)} at {lc} {rows[lc].iloc[0]}")
                if other and other[0] != 0:
                    found.append(f"{fname}: {path} is {'null' if value is None else value} but {cname} has "
                                 f"{other[0]:.6g} for {other[1]} (check: summary value differs from {cname})")
                    break
    return found


# --- 5_2: more spec-audit checks, each only where the task states the rule. Real misses: a crypto run filtered the
# input to [analysis_start, analysis_end] with analysis_end "2023-12-31" read as 2023-12-31 00:00 and lost the 08:00 and
# 16:00 settlements of that day; credit-migration runs saved p_value NaN for one rating (the others had values).
DATE_ONLY = r"\d{4}-\d{2}-\d{2}"
EXCLUSIVE_END = re.compile(r"exclusive|strictly before|\bbefore\b|<\s*`?end|half-open|\[[^\]\n]{0,60}\)", re.I)
TIME_COLUMN = re.compile(r"time|date|timestamp|datetime|^ts$", re.I)
_TASK_DIR: pathlib.Path | None = None  # the task folder solve.py last listed inputs of (input_files records it)
_INPUT_TIMES: dict = {}  # (path, size, mtime) -> list of input timestamps (cached: the audit runs after each step)


def _paragraph(text: str, at: int) -> str:
    start = max(text.rfind("\n\n", 0, at), 0)
    end = text.find("\n\n", at)
    return text[start:end if end >= 0 else len(text)]


def end_bounds(instruction: str, task_dir: pathlib.Path | None) -> list[str]:
    """The date-only end bounds (YYYY-MM-DD) of an analysis or date range the task states: a key whose name has
    "end" with a date-only value, in a parameters JSON the task names that key of, or written in the text
    (`analysis_end`: 2023-12-31, "from 2022-01-01 through 2023-12-31"). Not where the text calls the end exclusive."""
    import json

    found: list[str] = []
    for m in re.finditer(r"`?\b([a-z][a-z0-9_]*end[a-z0-9_]*)\b`?\s*(?:[:=]|is)\s*[`\"']?(%s)[`\"']?(?![T\d:])"
                         % DATE_ONLY, instruction):
        if not EXCLUSIVE_END.search(_paragraph(instruction, m.start())):
            found.append(m.group(2))
    for m in re.finditer(r"\bfrom\s+`?(%s)`?\s+(?:to|through|until|thru)\s+`?(%s)`?(?![T\d:])" % (DATE_ONLY, DATE_ONLY),
                         instruction, re.I):
        if not EXCLUSIVE_END.search(_paragraph(instruction, m.start())):
            found.append(m.group(2))

    def walk(value):
        if isinstance(value, dict):
            for key, inner in value.items():
                if isinstance(inner, (dict, list)):
                    yield from walk(inner)
                elif isinstance(inner, str) and "end" in str(key).lower() and re.fullmatch(DATE_ONLY, inner.strip()):
                    yield str(key), inner.strip()
        elif isinstance(value, list):
            for inner in value[:200]:
                yield from walk(inner)

    for path in input_files(task_dir, record=False) if task_dir else []:
        if path.suffix != ".json" or path.stat().st_size > 1_000_000:
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        for key, value in walk(data):
            named = list(re.finditer(r"(?<![\w])%s(?![\w])" % re.escape(key), instruction))
            if named and not any(EXCLUSIVE_END.search(_paragraph(instruction, n.start())) for n in named):
                found.append(value)
    return list(dict.fromkeys(found))


def _as_times(series):
    """A column as UTC timestamps (naive), or None: date-time text, or Unix epoch numbers (s, ms, us or ns)."""
    import pandas as pd

    values = series.dropna()
    if values.empty:
        return None
    numeric = pd.to_numeric(values, errors="coerce")
    if numeric.notna().all():
        median = float(numeric.abs().median())
        unit = "ns" if median > 1e17 else "us" if median > 1e14 else "ms" if median > 1e11 else \
            "s" if median > 1e8 else None
        if unit is None:
            return None
        times = pd.to_datetime(numeric, unit=unit, utc=True, errors="coerce")
    else:
        if not values.astype(str).str.match(r"\s*\d{4}-\d{2}-\d{2}").mean() >= 0.9:
            return None
        times = pd.to_datetime(values.astype(str), utc=True, errors="coerce", format="mixed")
    times = times.dropna()
    if len(times) < 0.9 * len(values):
        return None
    return times.dt.tz_localize(None)


def input_times(task_dir: pathlib.Path) -> list:
    """Every timestamp of the input tables (CSV/Parquet columns named like time or date), cached per file."""
    import pandas as pd

    found = []
    for path in input_files(task_dir, record=False):
        if path.suffix not in (".csv", ".parquet") or path.stat().st_size > 200_000_000:
            continue
        key = (str(path), path.stat().st_size, path.stat().st_mtime_ns)
        if key not in _INPUT_TIMES:
            times = []
            try:
                cols = [c for c in table_columns(path) if TIME_COLUMN.search(str(c))]
                if cols:
                    frame = pd.read_csv(path, usecols=cols) if path.suffix == ".csv" \
                        else pd.read_parquet(path, columns=cols)
                    for col in cols:
                        parsed = _as_times(frame[col])
                        if parsed is not None:
                            times.append(parsed)
            except Exception:
                times = []
            _INPUT_TIMES[key] = times
        found += _INPUT_TIMES[key]
    return found


def date_bound_problems(frames: dict, instruction: str, task_dir: pathlib.Path | None) -> list[str]:
    """A date-only end bound applied as midnight: a saved intraday timestamp column ends at or before <end> 00:00
    (and within two days of it) while the inputs have rows later on <end>."""
    import pandas as pd

    if task_dir is None or not frames:
        return []
    bounds = end_bounds(instruction, task_dir)
    if not bounds:
        return []
    found = []
    inputs = None
    for end_text in bounds:
        end = pd.Timestamp(end_text)
        for fname, frame in frames.items():
            for col in frame.columns:
                if not TIME_COLUMN.search(str(col)):
                    continue
                times = _as_times(frame[col])
                if times is None or times.empty or (times == times.dt.normalize()).all():
                    continue  # daily (or coarser) dates: a date-only bound is not in question
                last = times.max()
                if not (end - pd.Timedelta(days=2) <= last <= end):
                    continue
                if inputs is None:
                    inputs = input_times(task_dir)
                later = sum(int(((t > max(last, end)) & (t < end + pd.Timedelta(days=1))).sum()) for t in inputs)
                if later:
                    found.append(f"{fname}: column {col} ends at {last}, but the inputs have {later} row(s) on "
                                 f"{end_text} after 00:00: rows on {end_text} after 00:00 were dropped; a date-only "
                                 f"end bound includes the whole day ({end_text} 23:59:59.999...)")
                    break
    return found


P_VALUE_NAME = re.compile(r"(?:^|[_\-\s])p[_\-\s]?val(?:ue)?s?(?:$|[_\-\s])|^pval|^p[_\-]?value|_p$", re.I)
DOF_HINT = "; a test with 0 degrees of freedom has p_value 1.0, never NaN"  # 5_9 (credit migration, 5_8)
P_NAN_OK = re.compile(r"p[_\- ]?values?[^.\n]{0,80}\b(?:nan|null|none|missing|empty)\b|"
                      r"\b(?:nan|null|none|missing|empty)\b[^.\n]{0,40}p[_\- ]?values?", re.I)


def _sibling_objects(value, where: str = ""):
    """(path prefix, {label: object}) for every object or list that holds two or more objects."""
    if isinstance(value, dict):
        items = list(value.items())
    elif isinstance(value, list):
        items = [(f"[{i}]", inner) for i, inner in enumerate(value[:200])]
    else:
        return
    kids = {str(k): v for k, v in items if isinstance(v, dict)}
    if len(kids) >= 2:
        yield where, kids
    for k, inner in items:
        yield from _sibling_objects(inner, f"{where}{k}.")


def p_value_problems(jsons: dict, frames: dict, instruction: str) -> list[str]:
    """p-values (keys or columns named p_value, pvalue, p-value, *_p) outside [0, 1], NaN, or null/missing where
    their siblings have one. NaN is not reported where the task speaks of NaN/null p-values."""
    import math

    import pandas as pd

    nan_ok = bool(P_NAN_OK.search(instruction))
    found = []
    for fname, data in jsons.items():
        for path, name, value in _leaves(data):
            if not P_VALUE_NAME.search(name):
                continue
            if _is_number(value) and not 0 <= value <= 1:
                found.append(f"{fname}: {path} is {value:.6g}, a p-value outside [0, 1]")
            elif not nan_ok and isinstance(value, float) and math.isnan(value):
                found.append(f"{fname}: {path} is NaN, a p-value (a test that ran gives a number in [0, 1])"
                             + DOF_HINT)
        if nan_ok:
            continue
        for where, kids in _sibling_objects(data):  # the objects held by one object or one list
            for key in sorted({k for c in kids.values() for k in c if P_VALUE_NAME.search(str(k))}):
                have = [k for k, c in kids.items() if _is_number(c.get(key))]
                lack = [k for k, c in kids.items() if c.get(key) is None]
                if have and lack and len(have) >= len(lack):
                    state = "null" if key in kids[lack[0]] else "missing"
                    found.append(f"{fname}: {where}{lack[0]}.{key} is {state}, a p-value its siblings have "
                                 f"({have[0]}.{key} = {kids[have[0]][key]:.6g})" + DOF_HINT)
    for fname, frame in frames.items():
        for col in frame.columns:
            if not P_VALUE_NAME.search(str(col)):
                continue
            values = pd.to_numeric(frame[col], errors="coerce")
            bad = values[(values < 0) | (values > 1)]
            if len(bad):
                found.append(f"{fname}: column {col} has {len(bad)} value(s) outside [0, 1] (e.g. {bad.iloc[0]:.6g}), "
                             "but it holds p-values")
            nan = int(values.isna().sum())
            if nan and not nan_ok and values.notna().any():
                found.append(f"{fname}: column {col} is NaN/empty in {nan} of {len(values)} row(s) while the other "
                             "rows have a p-value (a test that ran gives a number in [0, 1])" + DOF_HINT)
    return found


SUM_ONE = re.compile(r"\b(?:must|should|always|will|to)?\s*(?:sums?|add(?:s)?\s+up)\s+to\s+(?:1(?:\.0+)?|one|unity)\b",
                     re.I)
SUM_INTERMEDIATE = re.compile(r"\bthen\b|scal|renormali[sz]|normali[sz]|before|input|/app/data|\bover that\b", re.I)


def _decimals(values) -> int:
    """The most decimals among the values (as saved), at most 12."""
    most = 0
    for v in values:
        text = repr(float(v))
        if "e" in text or "E" in text:
            return 12
        most = max(most, len(text.split(".")[1].rstrip("0")) if "." in text else 0)
    return min(most, 12)


def _round_tolerance(values, extra=()) -> float:
    """1e-6, or the error the values' own rounding allows (n values rounded to d decimals: n * 0.5e-d; whole numbers
    are taken as exact, as counts are)."""
    values = list(values)
    d = _decimals(values)
    tol = max(1e-6, len(values) * 0.5 * 10 ** -d if 0 < d < 12 else 0)
    d_extra = _decimals(extra) if extra else 0
    if 0 < d_extra < 12:
        tol += 0.5 * 10 ** -d_extra
    return tol


def sum_terms(instruction: str) -> list[str]:
    """The names the task states sum to 1: the backticked name, or the plural noun ("Hedge weights"), just before
    "must sum to one" in a sentence that is not about an intermediate step or an input."""
    terms = []
    for sentence in re.split(r"(?<=[.!?])\s+|\n[ \t]*\n|\n(?=[ \t]*[-*][ \t])", instruction):
        m = SUM_ONE.search(sentence)
        if not m or SUM_INTERMEDIATE.search(sentence):
            continue
        before = sentence[:m.start()].strip()
        code = re.search(r"`([A-Za-z_][\w.]*)`\s*(?:\([^()]*\))?\s*(?:values?|column|entries|weights)?\s*$", before)
        noun = re.search(r"\b([a-z][a-z_]*s)\s*$", before, re.I)
        if code:
            terms.append(code.group(1))
        elif noun and noun.group(1).lower() in ("weights", "shares", "allocations", "proportions", "fractions"):
            terms.append(noun.group(1).lower())
    return list(dict.fromkeys(terms))


def _sum_matches(term: str, name: str) -> bool:
    name = str(name).lower()
    return name == term.lower() or (term.islower() and term.endswith("s")
                                    and (name == term or name.endswith("_" + term)))


def sum_problems(jsons: dict, frames: dict, instruction: str) -> list[str]:
    """A JSON object or list of numbers, or a CSV column, named as the task states sums to 1, whose saved values do
    not (within 1e-6, or the rounding the saved values show). A CSV column is summed per group of its one text
    column with repeated values (a date or a portfolio), else whole."""
    terms = sum_terms(instruction)
    if not terms:
        return []
    import pandas as pd

    found = []
    for term in terms:
        for fname, data in jsons.items():
            for where, obj in _dicts(data):
                for key, value in obj.items():
                    if not _sum_matches(term, key):
                        continue
                    nums = list(value.values()) if isinstance(value, dict) else value if isinstance(value, list) \
                        else None
                    if not nums or not all(_is_number(v) for v in nums):
                        continue
                    total = float(sum(nums))
                    if abs(total - 1) > _round_tolerance(nums):
                        found.append(f"{fname}: {where + '.' if where else ''}{key} sums to {total:.8g}, but the task "
                                     f"states they sum to 1")
        for fname, frame in frames.items():
            for col in frame.columns:
                if not _sum_matches(term, col):
                    continue
                values = pd.to_numeric(frame[col], errors="coerce")
                if values.isna().any() or values.empty:
                    continue
                groups = [c for c in frame.columns if c != col and not pd.api.types.is_numeric_dtype(frame[c])
                          and frame[c].duplicated().any()]
                if len(groups) > 1:  # several: a date (or time) column groups the rows, else it is not clear
                    groups = [c for c in groups if TIME_COLUMN.search(str(c))]
                    if len(groups) != 1:
                        continue
                parts = values.groupby(frame[groups[0]]) if groups else [(None, values)]
                for label, part in parts:
                    total = float(part.sum())
                    if abs(total - 1) > _round_tolerance(part.tolist()):
                        found.append(f"{fname}: column {col} sums to {total:.8g}"
                                     + (f" for {groups[0]} {label}" if groups else "")
                                     + ", but the task states they sum to 1")
                        break
    return found


def total_problems(jsons: dict, frames: dict) -> list[str]:
    """A JSON field total_<x> against the sum of the one saved CSV column named <x> (or else the one row labelled
    <x>). Reported as a check only: a total can be defined otherwise (net of something, over a subset)."""
    import pandas as pd

    found = []
    for fname, data in jsons.items():
        for path, name, value in _leaves(data):
            m = re.fullmatch(r"total_(.+)", name)
            if not m or not _is_number(value):
                continue
            x = m.group(1)
            cols = [(c, f) for c, f in frames.items() if x in f.columns]
            rows = [] if cols else [(c, f) for c, f in frames.items() if len(f.columns) > 1
                                    and f[f.columns[0]].astype(str).eq(x).sum() == 1]
            if len(cols) + len(rows) != 1:
                continue
            if cols:
                cname, frame = cols[0]
                values = pd.to_numeric(frame[x], errors="coerce")
                what = f"column {x}"
            else:
                cname, frame = rows[0]
                row = frame[frame[frame.columns[0]].astype(str).eq(x)].iloc[0, 1:]
                values = pd.to_numeric(row, errors="coerce")
                what = f"row {x}"
            if values.isna().any() or values.empty:
                continue
            total = float(values.sum())
            if abs(total - value) > max(_round_tolerance(values.tolist(), [value]), 1e-9 * abs(total)):
                found.append(f"{fname}: {path} is {value:.8g} but the sum of {what} in {cname} is {total:.8g} "
                             "(check: a total against its table; fine if the task defines the total otherwise)")
    return found


# 5_6: booleans in a CSV written as Python's True/False where the task shows JSON-style true/false (b2_v5_5_r1,
# t1-binance-btc-participation-tca: "`is_empty_bucket` is `true` iff ..."; pandas wrote False, the checker counted rows
# equal to 'true' and found none, and pd.read_csv reads both spellings alike, so the model's own check could not see
# it). Only a column named on a line that shows `true`/`false` in code or says true/false (or a lowercase cell of a
# CSV example block), and only when that column's raw cells are all True/False. Holds final_answer once.
LOWER_BOOL = re.compile(r"`(?:true|false)`|(?<![\w/])true\s*/\s*false(?![\w/])")
UPPER_BOOL = re.compile(r"`(?:True|False)`|(?<![\w/])True\s*/\s*False(?![\w/])")
IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
BOOL_MSG = "{file}: booleans are written True/False; the task shows true/false (column {cols})"


def lowercase_bool_columns(instruction: str) -> set[str]:
    """Column names the task shows with lowercase true/false: the names on a line with `true`/`false` (in code) or
    "true/false" (and no True/False of its own), and the columns of a CSV example block whose cells are true/false."""
    names: set[str] = set()
    for line in instruction.splitlines():
        if LOWER_BOOL.search(line) and not UPPER_BOOL.search(line):
            names.update(IDENTIFIER.findall(line))
    for m in re.finditer(r"```[^\n`]*\n(.*?)```", instruction, re.S):
        rows = [ln.strip() for ln in m.group(1).splitlines() if ln.strip()]
        if len(rows) < 2 or "," not in rows[0]:
            continue
        header = [c.strip() for c in rows[0].split(",")]
        if not all(COLUMN_NAME.match(c) for c in header):
            continue
        for row in rows[1:]:
            cells = [c.strip() for c in row.split(",")]
            names.update(h for h, v in zip(header, cells) if v in ("true", "false"))
    names -= {"true", "false", "True", "False"}
    return names


def bool_text_problems(out: pathlib.Path, frames: dict, instruction: str) -> list[str]:
    """A saved CSV column the task shows as true/false whose raw text is Python's True/False (read without pandas)."""
    import csv as csvmod

    wanted = lowercase_bool_columns(instruction)
    if not wanted:
        return []
    found = []
    for fname in frames:
        cols = [c for c in frames[fname].columns if str(c) in wanted]
        if not cols:
            continue
        with (out / fname).open(encoding="utf-8-sig", newline="") as handle:
            rows = list(csvmod.reader(handle))
        if len(rows) < 2:
            continue
        header = rows[0]
        bad = []
        for col in cols:
            if str(col) not in header:
                continue
            i = header.index(str(col))
            cells = {r[i].strip() for r in rows[1:] if i < len(r) and r[i].strip() != ""}
            if cells and cells <= {"True", "False"}:
                bad.append(str(col))
        if bad:
            found.append(BOOL_MSG.format(file=fname, cols=", ".join(bad[:5])))
    return found


# 5_9: VaR/ES sanity (t1-dcc-garch-portfolio-var, b3_v5_8_r1: var_1pct_fhs = np.percentile(-sims, 1), the gain tail,
# saved about -0.03 with es_1pct_fhs about -0.0003, where the task states VaR as a positive loss; the head() output
# showed it and went unnoticed). Only where the task speaks of VaR or expected shortfall, and only for keys/columns
# named as VaR or ES (var_99, VaR, es_97_5, cvar, expected_shortfall), never a backtest count, a p-value, a return
# quantile, a contribution or a variance-like name. (a) a VaR/ES <= 0 where the task states VaR/losses as positive
# numbers (median over a column's rows; 0 is fine where the task clamps); (b) |ES| < |VaR| for the same name with
# var -> es (same level and method), same sign, in the same file (in most rows of a column). Holds final_answer once.
RISK_TASK = re.compile(r"\bC?VaR\b|(?i:value[- ]at[- ]risk|expected[- ]shortfall)")
VAR_PART = re.compile(r"(?<![a-z])(?:var|value_at_risk)(?![a-z])")
ES_PART = re.compile(r"(?<![a-z])(?:es|cvar|expected_shortfall|etl)(?![a-z])")
ES_NAMES = ("es", "cvar", "expected_shortfall", "etl")
NOT_RISK_PART = re.compile(
    r"(?<![a-z])(?:breach\w*|hits?|exceed\w*|violat\w*|count\w*|n|num\w*|kupiec|christoffersen|tests?|stat\w*|lr|p|"
    r"pval\w*|ratio\w*|backtest\w*|flags?|indicator\w*|rates?|dates?|times?|horizon\w*|conf\w*|levels?|alpha|"
    r"window\w*|days?|lookback|sims?|seeds?|methods?|models?|contrib\w*|marginal|component\w*|incremental|delta|"
    r"diffs?|difference\w*|change\w*|errors?|err|rel|relative|rets?|returns?|pnl|quantiles?|forward|total|implied|"
    r"local|reali[sz]ed|cond|conditional|weights?|share|frac\w*|ok|pass\w*|check\w*|z|zscore|t|nu|dof|df|scal\w*|"
    r"multiplier|cap\w*|limit\w*|budget\w*|target\w*|max\w*|min\w*|std|vol\w*|sigma|mean|avg|average|"
    r"variance|cov\w*)(?![a-z])")
LOSS_WORDS = re.compile(r"\bC?VaR\b|\bES\b|(?i:value[- ]at[- ]risk|expected[- ]shortfall|\bloss(?:es)?\b)")
POSITIVE_LOSS = re.compile(r"positive\s+(?:[\w$]+\s+){0,2}(?:loss(?:es)?|numbers?|magnitudes?|values?)\b|"
                           r"positive\s*=\s*loss|loss\s+convention|expressed\s+as\s+(?:a\s+)?loss(?:es)?\b", re.I)
VAR_MSG = ("{file}: {key} = {value} — VaR is a loss quantile (VaR = -quantile(returns, 1-a) = quantile(losses, a)) "
           "and ES >= VaR; check the tail you took")
VAR_PER_FILE = 2


# 5_10 (t1-fft-compound-poisson, b4_v5_10_r1: es, _ = discrete_var_es(...) took VaR as ES; flagged ES < VaR, it then
# set es = max(es, var), so every ES equalled its VaR): ES equal to its VaR twin in at least 2 pairs (and most pairs)
# of a file, or in most rows of a column, is flagged too (within SAME_REL: its VaR was interpolated, ES = lattice VaR).
VAR_EQ_MSG = ("{file}: {key} = {value} is (almost) equal to {var_key} — ES (the mean loss beyond VaR) is above VaR for a continuous "
              "loss; an ES set to max(ES, VaR) or a swapped unpacking (helpers return (VaR, ES) in that order) gives this")


SAME_REL = 1e-4  # an ES within 0.01% of its VaR (a real ES is several percent above it)


def _same(x, y) -> bool:
    return x != 0 and abs(x - y) <= SAME_REL * abs(x)


def positive_losses(instruction: str) -> bool:
    """Whether the task states VaR/ES or losses as positive numbers, in one sentence ("VaR at the 1% level (expressed
    as a positive decimal loss)", "All VaR and ES numbers should be positive loss magnitudes")."""
    for sentence in re.split(r"(?<=[.;!?])\s+|\n[ \t]*\n|\n(?=[ \t]*[-*][ \t]|[ \t]*\d+\.[ \t])", instruction):
        if LOSS_WORDS.search(sentence) and POSITIVE_LOSS.search(sentence):
            return True
    return False


def _risk_kind(name: str) -> str | None:
    """'var' or 'es' for a key path or column named as VaR or ES, else None."""
    low = name.lower()
    if NOT_RISK_PART.search(low):
        return None
    if ES_PART.search(low):
        return "es"
    return "var" if VAR_PART.search(low) else None


def _es_twins(name: str) -> list[str]:
    """The ES names for a VaR name at the same level and method (var_99_hist -> es_99_hist, cvar_99_hist, ...)."""
    low = name.lower()
    twins = [VAR_PART.sub(es, low) for es in ES_NAMES]
    return [t for t in twins if t != low]


def var_es_problems(jsons: dict, frames: dict, instruction: str) -> list[str]:
    import pandas as pd

    if not RISK_TASK.search(instruction):
        return []
    positive = positive_losses(instruction)
    zero_ok = bool(CLAMP.search(instruction))
    clamped = clamp_terms(instruction)  # a negative value there is already named by clamp_problems

    def covered(name: str) -> bool:
        return any(_matches(term, kind, name) for term, kind in clamped)

    found = []
    for fname, data in jsons.items():
        mine: list[str] = []
        equal: list[str] = []
        pairs = 0
        leaves = {path.lower(): (path, value, name) for path, name, value in _leaves(data) if _is_number(value)}
        for low, (path, value, name) in leaves.items():
            kind = _risk_kind(path)
            if kind is None:
                continue
            if positive and (value < 0 or (value == 0 and not zero_ok)):
                if covered(name):
                    continue
                mine.append(VAR_MSG.format(file=fname, key=path, value=f"{value:.6g}"))
            elif kind == "var":
                for twin in _es_twins(low):
                    if twin not in leaves:
                        continue
                    es_path, es, _ = leaves[twin]
                    pairs += 1
                    if _same(value, es):
                        equal.append(VAR_EQ_MSG.format(file=fname, key=es_path, value=f"{es:.6g}", var_key=path))
                    if es * value > 0 and abs(es) < abs(value) * (1 - 1e-6) - 1e-12:
                        mine.append(VAR_MSG.format(file=fname, key=es_path,
                                                   value=f"{es:.6g} (|ES| < |{path}| = {abs(value):.6g})"))
                    break
        if len(equal) >= 2 and len(equal) * 2 > pairs:
            mine.append(equal[0])
        found += mine[:VAR_PER_FILE]
    for fname, frame in frames.items():
        mine = []
        columns = {str(c).lower(): c for c in frame.columns}
        numeric = {}
        for low, col in columns.items():
            if _risk_kind(str(col)) is not None:
                values = pd.to_numeric(frame[col], errors="coerce")
                if values.notna().any():
                    numeric[low] = values
        for low, values in numeric.items():
            col, kind = columns[low], _risk_kind(str(columns[low]))
            usable = values.dropna()
            bad = int(((usable < 0) | ((usable == 0) & (not zero_ok))).sum())
            if positive and bad * 2 > len(usable):
                if covered(str(col)):
                    continue
                mine.append(VAR_MSG.format(file=fname, key=col, value=f"{usable.median():.6g} (median; <= 0 in {bad} "
                                                                       f"of {len(usable)} rows)"))
            elif kind == "var":
                for twin in _es_twins(low):
                    if twin not in numeric:
                        continue
                    es = numeric[twin]
                    both = values.notna() & es.notna() & (values * es > 0)
                    short = int((es[both].abs() < values[both].abs() * (1 - 1e-6) - 1e-12).sum())
                    same = int(((es[both] - values[both]).abs() <= SAME_REL * values[both].abs()).sum())
                    if same >= 2 and same * 2 > len(usable):
                        mine.append(VAR_EQ_MSG.format(file=fname, key=columns[twin], value=f"{es[both].median():.6g} "
                                                      f"(median; in {same} of {len(usable)} rows)", var_key=col))
                    if short and short * 2 > len(usable):
                        mine.append(VAR_MSG.format(file=fname, key=columns[twin],
                                                   value=f"{es[both].median():.6g} (median; |ES| < |{col}| in {short} "
                                                         f"of {len(usable)} rows)"))
                    break
        found += mine[:VAR_PER_FILE]
    return found


# 5_10: hedging P&L sanity (t1-delta-hedging-pnl-simulation, b3r_v5_9_r1: liquidation written cash -= shares * S, the
# hedge P&L saved -40 to -125 against a premium of 8.7; the skill's "a P&L far larger than the premium is a bug" went
# unheeded). Only where the task hedges an option and speaks of P&L, and only in a JSON file that saves both an option
# price/premium and a P&L: a median |P&L| over the file's P&L values above PNL_RATIO times the premium holds
# final_answer once (5_10 rerun: with the liquidation fixed, cash = -premium for the sold call left -16 against 8.7).
HEDGE_TASK = re.compile(r"\bhedg\w*", re.I)
OPTION_TASK = re.compile(r"\b(?:options?|calls?|puts?|premium)\b", re.I)
PNL_TASK = re.compile(r"\bP&L\b|\bpnl\b|profit and loss", re.I)
PREMIUM_NAME = re.compile(r"^(?:(?:option|call|put|bs|initial|t0)_)?(?:price|premium|value)(?:_t0|_0)?$|^premium\w*$", re.I)
PNL_NAME = re.compile(r"(?<![a-z])(?:pnl|p_?and_?l|p_l)(?![a-z])", re.I)
NOT_PNL_NAME = re.compile(r"(?<![a-z])(?:std|stdev|vol\w*|var|variance|sharpe|ratio|count|n|num\w*|pct|percent|"
                          r"rel|relative|per\w*|unhedged|naked|gross)(?![a-z])", re.I)
PNL_RATIO = 1.5
PNL_MSG = ("{file}: {key} = {value} ({ratio:.1f}x the option premium {premium}, {pkey}; median of {n} P&L values) — "
           "a delta hedge offsets most of the option's move, so its P&L is a fraction of the premium; check the cash "
           "ledger signs (selling the option brings in its premium, cash starts at +premium; buying shares spends "
           "cash; selling or liquidating returns S times shares; the short option pays its payoff at expiry)")


def hedge_pnl_problems(jsons: dict, instruction: str) -> list[str]:
    if not (HEDGE_TASK.search(instruction) and OPTION_TASK.search(instruction) and PNL_TASK.search(instruction)):
        return []
    found = []
    for fname, data in jsons.items():
        leaves = [(path, name, value) for path, name, value in _leaves(data) if _is_number(value)]
        premiums = [(abs(value), path) for path, name, value in leaves if PREMIUM_NAME.match(name) and value != 0]
        if not premiums:
            continue
        premium, pkey = max(premiums)
        pnls = sorted((abs(value), path, value) for path, name, value in leaves
                      if PNL_NAME.search(name) and not NOT_PNL_NAME.search(name))
        if not pnls:
            continue
        typical = statistics.median(v[0] for v in pnls)
        if typical > PNL_RATIO * premium:
            _, path, value = pnls[-1]
            found.append(PNL_MSG.format(file=fname, key=path, value=f"{value:.6g}", ratio=typical / premium,
                                        premium=f"{premium:.6g}", pkey=pkey, n=len(pnls)))
    return found


# 5_10: swapped regression coefficients (t1-etf-cross-asset-lead-lag, b4_v5_10_r1 and learn_v5_2_r1:
# beta, alpha = np.linalg.lstsq(column_stack([ones, x]), y)[0], saving the intercept as beta; the loaded skill's
# "take intercept and slopes by name" went unheeded). In objects (or CSV rows) holding both alpha and beta, |alpha|
# more than AB_RATIO times |beta| in at least 2 fits and most of them is flagged.
AB_RATIO = 10.0
AB_MSG = ("{file}: {where}alpha = {alpha} and beta = {beta} (|alpha| > {ratio:.0f}x |beta| in {bad} of {n} fits) — an "
          "intercept is usually tiny next to the slope; check the coefficient order (np.linalg.lstsq on "
          "column_stack([ones, x]) returns [intercept, slope]; helpers.regression.ols_named names them)")


def alpha_beta_problems(jsons: dict, frames: dict) -> list[str]:
    import pandas as pd

    def swapped(a, b) -> bool:
        return abs(a) > AB_RATIO * abs(b)

    found = []
    for fname, data in jsons.items():
        fits = []
        for where, obj in _dicts(data):
            keys = {str(k).lower(): v for k, v in obj.items()}
            a, b = keys.get("alpha"), keys.get("beta")
            if _is_number(a) and _is_number(b):
                fits.append((where, a, b))
        bad = [f for f in fits if swapped(f[1], f[2])]
        if len(bad) >= 2 and len(bad) * 2 > len(fits):
            where, a, b = bad[0]
            found.append(AB_MSG.format(file=fname, where=f"{where}." if where else "", alpha=f"{a:.6g}",
                                       beta=f"{b:.6g}", ratio=AB_RATIO, bad=len(bad), n=len(fits)))
    for fname, frame in frames.items():
        cols = {str(c).lower(): c for c in frame.columns}
        if "alpha" not in cols or "beta" not in cols:
            continue
        a = pd.to_numeric(frame[cols["alpha"]], errors="coerce")
        b = pd.to_numeric(frame[cols["beta"]], errors="coerce")
        ok = a.notna() & b.notna()
        bad = int((a[ok].abs() > AB_RATIO * b[ok].abs()).sum())
        if bad >= 2 and bad * 2 > int(ok.sum()):
            found.append(AB_MSG.format(file=fname, where="", alpha=f"{a[ok].median():.6g} (median)",
                                       beta=f"{b[ok].median():.6g}", ratio=AB_RATIO, bad=bad, n=int(ok.sum())))
    return found

# 5_12: a volatility saved in percent units (t1-barrier-garch-var, b2r_v5_6_r1: the GARCH fit ran on 100 * returns
# and garch_vol = 25.6, i.e. 2560%, went into the barrier pricer; price 44 against 13). A JSON leaf or CSV column named
# as a volatility (vol, volatility, *_vol, vol_*; the parent key for a "value" leaf) above VOL_MAX is flagged; sigma,
# vol-of-vol, volume, percent and ratio names are left alone.
VOL_MAX = 2.0
VOL_NAME = re.compile(r"(?<![a-z])(?:vol|volatility|\w+_vol|vol_\w+|\w+_volatility)(?![a-z])", re.I)
NOT_VOL_NAME = re.compile(r"vol_of_vol|volume|vov|pct|percent|ratio|bps|_bp\b|vix|count|n_|rank|t_?stat|z_?score|"
                          r"share|contribution", re.I)
VOL_MSG = ("{file}: {key} = {value} looks like a volatility in percent units (a fit on 100 * returns?); convert it back "
           "(sigma / 100, variance / 100^2) before using or saving it")


def vol_scale_problems(jsons: dict, frames: dict) -> list[str]:
    import pandas as pd

    found = []
    for fname, data in jsons.items():
        for path, name, value in _leaves(data):
            key = name if name not in ("value", "estimate") else path.split(".")[-2] if "." in path else name
            if (_is_number(value) and VOL_NAME.fullmatch(key) and not NOT_VOL_NAME.search(key)
                    and abs(value) > VOL_MAX):
                found.append(VOL_MSG.format(file=fname, key=path, value=f"{value:.6g}"))
                break
    for fname, frame in frames.items():
        for col in frame.columns:
            name = str(col)
            if not VOL_NAME.fullmatch(name) or NOT_VOL_NAME.search(name):
                continue
            values = pd.to_numeric(frame[col], errors="coerce").dropna()
            if len(values) and values.abs().median() > VOL_MAX:
                found.append(VOL_MSG.format(file=fname, key=col, value=f"{values.abs().median():.6g} (median)"))
                break
    return found


# 5_12: a VaR/ES/loss summary value in other units than the same number saved elsewhere (t1-standard-var-methods,
# learnrl_v5_2_r1: var_range_99 held return fractions 0.021 while var_1day.csv held the dollar VaR 21056.26 on the
# task's $1,000,000 portfolio). A JSON leaf in (0, 1) named as VaR/ES (_risk_kind) or a loss, whose value times a
# notional stated in the task equals a number saved in another output, is flagged.
NOTIONAL = re.compile(r"\$\s?([\d,]{4,}(?:\.\d+)?)|\b(?:notional|portfolio value|position size|capital)\b"
                      r"[^.\n]{0,40}?([\d,]{4,}(?:\.\d+)?)", re.I)
LOSS_NAME = re.compile(r"(?<![a-z])loss(?:es)?(?![a-z])", re.I)
SCALE_MSG = ("{file}: {key} = {value} is {other} / {notional:,.0f} — the task states amounts on a {notional:,.0f} "
             "position; report it in the same units as {where}")


def notional_scale_problems(jsons: dict, frames: dict, instruction: str) -> list[str]:
    import bisect

    import pandas as pd

    notionals = set()
    for m in NOTIONAL.finditer(instruction):
        try:
            value = float((m.group(1) or m.group(2)).replace(",", ""))
        except ValueError:
            continue
        if value >= 1000:
            notionals.add(value)
    if not notionals:
        return []
    big: list[tuple[float, str]] = []
    for fname, data in jsons.items():
        big += [(abs(float(v)), f"{fname}:{p}") for p, _, v in _all_numbers(data) if abs(v) >= 1]
    for fname, frame in frames.items():
        for col in frame.columns:
            values = pd.to_numeric(frame[col], errors="coerce").dropna().to_numpy()[:5000]
            big += [(abs(float(v)), f"{fname}:{col}") for v in values if abs(v) >= 1]
    if not big:
        return []
    big.sort()
    keys = [b[0] for b in big]
    found = []
    for fname, data in jsons.items():
        for path, name, value in _all_numbers(data):  # 6_1: list members too (var_range_99 = [min, max])
            if not 0 < abs(value) < 1:
                continue
            if _risk_kind(path) is None and not LOSS_NAME.search(name):
                continue
            for notional in sorted(notionals):
                target = abs(value) * notional
                i = bisect.bisect_left(keys, target * (1 - 1e-7))
                if i < len(keys) and abs(keys[i] - target) <= 1e-7 * target + 1e-6 and not big[i][1].startswith(fname):
                    found.append(SCALE_MSG.format(file=fname, key=path, value=f"{value:.6g}", other=f"{keys[i]:.6g}",
                                                  notional=notional, where=big[i][1]))
                    break
            if found and found[-1].startswith(f"{fname}:"):
                break
    return found


# 5_12: estimates of one quantity by several methods that disagree (t1-mc-greek-surface-1, b1_v5_4_r1: the
# likelihood-ratio weights used a fresh Z that did not generate S_T, so LR delta was 0.0001 against fd/pathwise
# 0.587). Sibling keys named as methods (fd, pathwise, lr, mc, analytic, bs, ...) holding numbers (or {"value": x})
# for one quantity: a value off the group's median by more than a factor 2, or of the opposite sign, is flagged.
METHOD_KEYS = {"fd", "finite_difference", "finite_diff", "bump", "pathwise", "pw", "ipa", "lr", "likelihood_ratio",
               "score", "mc", "monte_carlo", "montecarlo", "analytic", "analytical", "closed_form", "exact", "bs",
               "black_scholes", "formula", "tree", "binomial", "pde", "fft", "crn"}
AGREE_MSG = ("{file}: {key} = {value} disagrees with the other methods for the same quantity ({others}) — estimates "
             "of one quantity agree up to noise; check the estimator that is off (its formula, and that it uses the "
             "same draws that generated the paths)")


def method_agreement_problems(jsons: dict) -> list[str]:
    import statistics as _st

    def number(v):
        if isinstance(v, dict):
            v = v.get("value")
        return float(v) if _is_number(v) else None

    found = []
    for fname, data in jsons.items():
        for where, obj in _dicts(data):
            group = {k: number(v) for k, v in obj.items() if str(k).lower() in METHOD_KEYS}
            group = {k: v for k, v in group.items() if v is not None}
            if len(group) < 2:
                continue
            values = list(group.values())
            top = max(abs(v) for v in values)
            mid = _st.median(values)
            if top == 0 or abs(mid) < 1e-3 * top:
                continue
            worst = max(group, key=lambda k: abs(math.log(abs(group[k] / mid))) if group[k] * mid > 0 else 1e9)
            v = group[worst]
            if v * mid <= 0 or not 0.5 <= v / mid <= 2.0:
                others = ", ".join(f"{k} {x:.6g}" for k, x in group.items() if k != worst)
                found.append(AGREE_MSG.format(file=fname, key=f"{where}.{worst}" if where else worst,
                                              value=f"{v:.6g}", others=others))
                break
    return found


# 5_12: a count named for prices that holds the number of returns (t1-asian-option-levy-curran, all v5 runs:
# n_prices = len(log_returns) = 692 against 693 closes). An integer JSON leaf named n_/num_/number_of_ + prices/closes
# that is one less than the row count of an input table, where no input table has that many rows, is flagged.
PRICE_COUNT = re.compile(r"^(?:n|num|number_of|count)_?(?:prices|closes|close|price_points)$", re.I)
COUNT_MSG = ("{file}: {key} = {value} is one less than the {rows} rows of {input} — the name counts prices "
             "(rows), not returns")


def count_name_problems(jsons: dict, task_dir) -> list[str]:
    import pandas as pd

    if task_dir is None:
        return []
    rows = {}
    for path in input_files(task_dir, record=False):
        if path.suffix.lower() == ".csv":
            try:
                rows[path.name] = len(pd.read_csv(path))
            except Exception:
                continue
    if not rows:
        return []
    found = []
    for fname, data in jsons.items():
        for path, name, value in _leaves(data):
            if not (isinstance(value, int) and not isinstance(value, bool) and PRICE_COUNT.match(name)):
                continue
            if value in rows.values():
                continue
            match = [k for k, n in rows.items() if n == value + 1]
            if match:
                found.append(COUNT_MSG.format(file=fname, key=path, value=value, rows=value + 1, input=match[0]))
    return found

# 5_12: a trade ledger with a BUY and a SELL of one instrument on one date (t1-bollinger-backtest-aapl, b2r_v5_6_r1:
# the exit set in_position = False and the entry test ran on the same bar, re-entering on the exit day).
SIDE_COLUMN = re.compile(r"type|side|action|direction|trade_type|signal", re.I)
LEDGER_DATE = re.compile(r"exec(?:ution)?_date|fill_date|trade_date", re.I)
LEDGER_MSG = ("{file}: a BUY and a SELL of {what} on the same {col} {when} — one position at a time: an exit that "
              "fills on a day blocks a new entry that day; skip the entry check after an exit")


def ledger_problems(frames: dict) -> list[str]:
    found = []
    for fname, frame in frames.items():
        side = next((c for c in frame.columns if SIDE_COLUMN.fullmatch(str(c))), None)
        if side is None:
            continue
        sides = frame[side].astype(str).str.strip().str.upper()
        if not (sides.eq("BUY").any() and sides.eq("SELL").any()):
            continue
        dcol = (next((c for c in frame.columns if LEDGER_DATE.fullmatch(str(c))), None)
                or next((c for c in frame.columns if str(c).lower() == "date"), None))
        if dcol is None:
            continue
        tcol = next((c for c in frame.columns if re.fullmatch(r"ticker|symbol|asset|instrument", str(c), re.I)), None)
        keys = [tcol, dcol] if tcol is not None else [dcol]
        both = frame.assign(_side=sides).groupby(keys)["_side"].agg(lambda s: {"BUY", "SELL"} <= set(s))
        if both.any():
            first = both[both].index[0]
            what = f"{first[0]}" if tcol is not None else "the asset"
            when = first[1] if tcol is not None else first
            found.append(LEDGER_MSG.format(file=fname, what=what, col=dcol, when=when))
    return found


# 5_12: a backtest whose hit rate is near 0 (t1-alpha-hedge-strategy, b1_v5_4_r1 and two eval runs: weights set on
# rebalance days only and ffill over 0.0 did nothing, so the book was flat on most days; hit_rate 0.026).
HIT_RATE = re.compile(r"(?:daily_)?hit_rate|win_rate|pct_positive_days", re.I)
HIT_MSG = ("{file}: {key} = {value} — almost no day has a positive return; are positions held between rebalance "
           "dates (weights carried forward, not zero on non-rebalance days)?")


def hit_rate_problems(jsons: dict) -> list[str]:
    found = []
    for fname, data in jsons.items():
        for path, name, value in _leaves(data):
            if HIT_RATE.fullmatch(name) and _is_number(value) and 0 <= value < 0.1:
                found.append(HIT_MSG.format(file=fname, key=path, value=f"{value:.6g}"))
                break
    return found


# 5_12: a date saved as "January 31, 2025" where the task shows no such form (t1-sec-10k-report-long,
# learn_v5_2_r1: the iXBRL display text was saved; its value is 2025-01-31).
MONTH_DATE = re.compile(r"^(?:January|February|March|April|May|June|July|August|September|October|November|"
                        r"December)\s+\d{1,2},\s+\d{4}$")
MONTH_IN_TEXT = re.compile(r"\b(?:January|February|March|April|May|June|July|August|September|October|November|"
                           r"December)\s+\d{1,2},\s+\d{4}\b")
MONTH_MSG = ("{file}: {key} = {value!r} — a date written out in words; save it as YYYY-MM-DD (an iXBRL date fact's "
             "value is ISO, its displayed text is not)")


def month_date_problems(jsons: dict, instruction: str) -> list[str]:
    if MONTH_IN_TEXT.search(instruction):
        return []
    found = []
    for fname, data in jsons.items():
        for path, name, value in _leaves(data):
            if "date" in name.lower() and isinstance(value, str) and MONTH_DATE.match(value.strip()):
                found.append(MONTH_MSG.format(file=fname, key=path, value=value))
                break
    return found


# 5_12: keys the task lists as `name_{a,b,c}` (t1-residual-momentum, v4_12_train_r2: saved n_oos_months_a for
# n_oos_months_model_a). Only in the part of the task after its first Output heading, and only a prefix of 3 or
# more characters (math such as `r_{i,t}` is not a key list). A listed key missing from every saved JSON is flagged.
OUTPUT_SECTION = re.compile(r"(?im)^#{1,4}\s*(?:\d+[.)]?\s*)?(?:outputs?|deliverables?|output files?)\b")
BRACE_KEYS = re.compile(r"`([A-Za-z][\w]{2,})\{([A-Za-z0-9]+(?:,\s?[A-Za-z0-9]+)+)\}(\w*)`")
BRACE_MSG = "{file}: key(s) the task lists missing: {keys}; save every key the task lists"


def brace_key_problems(jsons: dict, instruction: str) -> list[str]:
    m = OUTPUT_SECTION.search(instruction)
    if m is None or not jsons:
        return []
    wanted = []
    for b in BRACE_KEYS.finditer(instruction[m.start():]):
        wanted += [b.group(1) + v.strip() + b.group(3) for v in b.group(2).split(",")]
    if not wanted:
        return []
    saved = {name for data in jsons.values() for _, name, _ in _leaves(data)}
    saved |= {str(k) for data in jsons.values() for _, obj in _dicts(data) for k in obj}
    missing = [k for k in dict.fromkeys(wanted) if k not in saved]
    if not missing:
        return []
    target = max(jsons, key=lambda f: len(str(jsons[f])))
    return [BRACE_MSG.format(file=target, keys=_keys(missing))]


# 5_12: one record of a list of like records with several numbers exactly 0 that every sibling has non-zero
# (t1-yield-curve-bond-immunization, v4_12_train_r2: the FRN record saved accrued, coupon and yield as 0, a default
# left in place). Counts, flags, indices and similar names are left alone.
ZERO_SKIP = re.compile(r"count|^n_|_n$|num|flag|index|idx|lag|seed|rank|missing|nan|drop|violation|error|breach|fail|"
                       r"exceed|outlier|dup|zero|min|lower|start|offset|day|bin|rf", re.I)
ZERO_MSG = ("{file}: {where} has {keys} exactly 0 while every other record has a value — a default left in place? "
            "compute them for this record too")


def _record_groups(value, where=""):
    if isinstance(value, list):
        if len(value) >= 3 and all(isinstance(x, dict) for x in value):
            yield where, list(enumerate(value))
        for i, x in enumerate(value[:200]):
            yield from _record_groups(x, f"{where}[{i}]")
    elif isinstance(value, dict):
        vals = list(value.values())
        if len(vals) >= 3 and all(isinstance(x, dict) for x in vals) and len({frozenset(x) for x in vals}) == 1:
            yield where, list(value.items())
        for k, x in value.items():
            yield from _record_groups(x, f"{where}.{k}" if where else str(k))


def zero_record_problems(jsons: dict) -> list[str]:
    found = []
    for fname, data in jsons.items():
        for where, records in _record_groups(data):
            for label, rec in records:
                zeros = [k for k, v in rec.items() if _is_number(v) and v == 0 and not ZERO_SKIP.search(str(k))
                         and all(_is_number(o.get(k)) and o.get(k) != 0 for lab, o in records if lab != label)]
                if len(zeros) >= 2:
                    found.append(ZERO_MSG.format(file=fname, where=f"{where}[{label}]" if where else str(label),
                                                 keys=_keys(zeros)))
                    break
            if found and found[-1].startswith(f"{fname}:"):
                break
    return found


# 5_12: lints of the agent's own scripts, held once at final_answer (solve.py). (a) the convexity term taken twice
# (t1-first-passage-time, b1_v5_4_r1: mu_rn = r - D - 0.5 sigma^2, drift = mu_rn, then (drift - 0.5 sigma^2) dt);
# (b) bumped revaluations that draw new random numbers from one shared generator (t1-cme-hdd-option-pricing,
# b1_v5_4_r1: compute_mc_price(..., rng_base) called for each bump, each call drawing afresh; kappa_sens -5.8 vs -8.1).
HALF_VAR = (r"(?:0\.5\s*\*\s*\(?\s*\w*sig\w*\s*\*\*\s*2|\(?\s*\w*sig\w*\s*\*\*\s*2\s*\)?\s*/\s*2(?:\.0)?|"
            r"0\.5\s*\*\s*\w*(?:var|sig2|sigma2)\b)")
ASSIGN = re.compile(r"^\s*(\w+)\s*=\s*([^\n#]*)", re.M)
CONVEXITY_MSG = ("{script}: `{line}` subtracts 0.5 sigma^2 from {name}, which already includes -0.5 sigma^2 "
                 "({origin}); the log drift takes the convexity term once")
DRAW_METHODS = {"standard_normal", "normal", "random", "uniform", "multivariate_normal", "integers", "choice",
                "poisson", "exponential", "standard_t", "gamma", "lognormal"}
BUMP_WORD = re.compile(r"up|down|plus|minus|bump|shock|dn\b", re.I)
CRN_MSG = ("{script}: {func}(...) is called {k} times for bumped inputs with the same generator {rng}, so each "
           "revaluation draws new random numbers; bumped Greeks must reuse the same draws (create "
           "np.random.default_rng(seed) inside the pricer, or pass one pre-drawn array)")


def _convexity_twice(name: str, src: str) -> list[str]:
    last: dict[str, tuple[str, int]] = {}
    for m in ASSIGN.finditer(src):
        last[m.group(1)] = (m.group(2), src.count("\n", 0, m.start()) + 1)
    with_half = {}
    for var, (expr, line) in last.items():
        if (re.search(r"-\s*" + HALF_VAR, expr, re.I) and not re.search(r"\b(?:d1|d2|price|call|put)\b", var)
                and not re.search(r"\bexp\s*\(", expr)):  # a price built with exp(...) is not a drift
            with_half[var] = f"{var} line {line}"
    for var, (expr, line) in last.items():  # an alias: drift = mu_rn
        alias = expr.strip()
        if var not in with_half and alias in with_half:
            with_half[var] = with_half[alias]
    found = []
    for var, origin in with_half.items():
        pattern = re.compile(r"\b" + re.escape(var) + r"\b\s*-\s*" + HALF_VAR, re.I)
        for number, raw in enumerate(src.splitlines(), 1):
            code = raw.split("#")[0]
            target = re.match(r"\s*(\w+)\s*=[^=]", code)
            if target and last.get(target.group(1), ("", number))[1] != number:
                continue  # overwritten later: this line has no effect
            if pattern.search(code):
                found.append(CONVEXITY_MSG.format(script=name, line=code.strip()[:90], name=var, origin=origin))
                return found
    return found


def _shared_draws(name: str, src: str) -> list[str]:
    import ast
    import collections

    try:
        tree = ast.parse(src)
    except SyntaxError:
        return []
    drawing = {}
    for f in ast.walk(tree):
        if isinstance(f, ast.FunctionDef):
            params = [a.arg for a in f.args.args]
            used = {params.index(c.func.value.id) for c in ast.walk(f)
                    if isinstance(c, ast.Call) and isinstance(c.func, ast.Attribute)
                    and isinstance(c.func.value, ast.Name) and c.func.value.id in params
                    and c.func.attr in DRAW_METHODS}
            if used:
                drawing[f.name] = (used, params)
    calls = collections.Counter()
    for c in ast.walk(tree):
        if not (isinstance(c, ast.Call) and isinstance(c.func, ast.Name) and c.func.id in drawing):
            continue
        used, params = drawing[c.func.id]
        bumped = any(isinstance(a, ast.BinOp) or (isinstance(a, ast.Name) and BUMP_WORD.search(a.id))
                     for a in list(c.args) + [k.value for k in c.keywords])
        if not bumped:
            continue
        for i in used:
            rng = None
            if i < len(c.args) and isinstance(c.args[i], ast.Name):
                rng = c.args[i].id
            for k in c.keywords:
                if k.arg == params[i] and isinstance(k.value, ast.Name):
                    rng = k.value.id
            if rng:
                calls[(c.func.id, rng)] += 1
    return [CRN_MSG.format(script=name, func=f, k=k, rng=rng) for (f, rng), k in calls.items() if k >= 2][:1]


AUX_SCRIPT = re.compile(r"^(?:verify|check|test|debug|scratch|explore|inspect|tmp)", re.I)


def script_problems(scripts, instruction: str = "") -> list[str]:
    """Lint findings for the agent's saved scripts (paths); each holds final_answer (solve.py). 6_9: cross-check and
    scratch scripts (verify*, check*, test*, debug*, ...) produce no outputs and are not linted (a passing run's
    verify.py flipped a sign twice on purpose)."""
    scripts = [s for s in scripts if not AUX_SCRIPT.match(pathlib.Path(s).name)]
    found = []
    if instruction:  # 6_2
        try:
            found += task_script_problems(scripts, instruction)
        except Exception as exc:
            log(f"task script lint failed: {type(exc).__name__}: {exc}")
    found += more_script_problems(scripts)  # 6_5
    if instruction:
        found += mle_method_problems(scripts, instruction)  # 6_10
    for path in scripts:
        try:
            src = pathlib.Path(path).read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        name = pathlib.Path(path).name
        for lint in (_convexity_twice, _shared_draws, _double_flip, _nan_on_portfolio, _min_periods_one,
                     _resample_tie):  # 6_5: last
            try:
                found += lint(name, src)
            except Exception as exc:
                log(f"script lint failed: {type(exc).__name__}: {exc}")
    return found[:3]

# 6_1: a negative mean-reversion speed (t1-cme-hdd-option-pricing, fix_v5_12_r1: the task fits dx_t = a + b x_t
# (kappa = -b / dt); the script regressed x_{t+1} = a + b x_t, b about 0.3, and still took kappa = -b / dt = -292).
# A JSON leaf named kappa (or *_kappa, mean_reversion*, speed of reversion) below 0 is flagged.
KAPPA_NAME = re.compile(r"(?:\w+_)?kappa(?:_\w+)?|mean_reversion(?:_speed|_rate)?|reversion_speed", re.I)
NOT_KAPPA = re.compile(r"sens|bump|delta|diff|change|se$|_se\b|std|stderr|t_?stat|pval|p_value|ci_|lower|upper", re.I)
KAPPA_MSG = ("{file}: {key} = {value} — a mean-reversion speed is positive; check the regression form: for "
             "dx = a + b x, kappa = -b / dt; for x_next = a + b x, kappa = (1 - b) / dt (Euler) or -ln(b) / dt")


def kappa_problems(jsons: dict) -> list[str]:
    found = []
    for fname, data in jsons.items():
        for path, name, value in _leaves(data):
            key = name if name not in ("value", "estimate") else path.split(".")[-2] if "." in path else name
            if _is_number(value) and value < 0 and KAPPA_NAME.fullmatch(key) and not NOT_KAPPA.search(key):
                found.append(KAPPA_MSG.format(file=fname, key=path, value=f"{value:.6g}"))
                break
    return found

# 6_1: a JSON file mostly made of exact zeros (t1-sec-10k-report-long, fix_v5_12_r1: 75 fields set to 0 as
# placeholders with few requests left). At least ZERO_MIN numbers exactly 0 and at least ZERO_SHARE of the file's
# numbers, counts, flags, indices and similar names left out.
ZERO_MIN, ZERO_SHARE = 5, 0.3
ZERO_FILE_SKIP = re.compile(r"(^|_)(n|num|count|counts|cnt|is|has|flag|idx|index|rank|id|seed|n_\w+)(_|$)|count|"
                            r"violation|error|breach|fail|miss|exceed|nan|null|inf|warning|default|zero|lag|order|"
                            r"position|signal|trade|state|regime|bool|digit|decimal|iteration|iter", re.I)
ZEROS_MSG = ("{file}: {k} of {n} numbers are exactly 0 ({examples}, ...) — placeholders? compute every field "
             "(never default to 0)")


def zero_file_problems(jsons: dict) -> list[str]:
    found = []
    for fname, data in jsons.items():
        cand = [(path, value) for path, name, value in _leaves(data)
                if _is_number(value) and not isinstance(value, bool) and not ZERO_FILE_SKIP.search(name)]
        zeros = [path for path, value in cand if value == 0]
        if len(zeros) >= ZERO_MIN and len(zeros) >= ZERO_SHARE * len(cand):
            found.append(ZEROS_MSG.format(file=fname, k=len(zeros), n=len(cand), examples=", ".join(zeros[:3])))
    return found


# 6_1: "scale the 1-day VaR by sqrt(10)" not followed (t1-standard-var-methods, fix_v5_12_r1: 10-day VaR rebuilt as
# mu * 10 + z sigma sqrt(10), 2.78x the 1-day value instead of 3.162x). For each such sentence (optionally after a
# parenthesised method list), the saved 1-day and N-day tables are joined on their shared text and level columns and
# a column named for the quantity whose N-day / 1-day ratio is off sqrt(N) by more than 0.5% is flagged.
SQRT_RULE = re.compile(r"(?:\(([^)]{1,120})\)[^.\n(]{0,40}?|(?<![)\w]))scal\w*\s+the\s+(?:1|one)[- ]day\s+(\w+)\s+"
                       r"by\s+(?:sqrt\((\d+)\)|√\s*(\d+)|the\s+square\s+root\s+of\s+(\d+))", re.I)
SQRT_MSG = ("{file}: {col} for {label} is {vh:.6g}, {ratio:.4f} x the {one} value; the task scales the 1-day {qty} by "
            "sqrt({h}) = {root:.4f} (multiply the final 1-day number, mean term included)")


def _norm_name(text) -> str:
    return re.sub(r"[^a-z0-9]", "", str(text).lower())


def sqrt_scale_problems(frames: dict, instruction: str) -> list[str]:
    import pandas as pd

    found = []
    for m in SQRT_RULE.finditer(instruction):
        qty, h = m.group(2).lower(), int(m.group(3) or m.group(4) or m.group(5))
        methods = [_norm_name(x) for x in re.split(r",|\band\b", m.group(1) or "") if _norm_name(x)]
        one = [n for n in frames if re.search(r"(?<!\d)1_?d(ay)?(?![a-z])", n, re.I)]
        many = [n for n in frames if re.search(rf"(?<!\d){h}_?d(ay)?(?![a-z])", n, re.I)]
        for a in one:
            for b in many:
                fa, fb = frames[a], frames[b]
                keys = [c for c in fa.columns if c in fb.columns and not pd.api.types.is_numeric_dtype(fa[c])]
                levels = [c for c in fa.columns if c in fb.columns
                          and re.fullmatch(r"alpha|level|confidence(_level)?|cl|q", str(c), re.I)]
                cols = [c for c in fa.columns if c in fb.columns and _norm_name(qty) in _norm_name(c)]
                if not keys or not cols:
                    continue
                joined = fa.merge(fb, on=keys + levels, suffixes=("_1", "_h"))
                for _, row in joined.iterrows():
                    if methods and not any(_norm_name(row[k]) in methods for k in keys):
                        continue
                    for c in cols:
                        v1, vh = float(row[f"{c}_1"]), float(row[f"{c}_h"])
                        if v1 and abs(vh / v1 / math.sqrt(h) - 1) > 0.005:
                            label = " ".join(str(row[k]) for k in keys + levels)
                            found.append(SQRT_MSG.format(file=b, col=c, label=label, vh=vh, ratio=vh / v1, one=a,
                                                         qty=qty, h=h, root=math.sqrt(h)))
                            return found
    return found


# 6_1: a sign flip applied twice (t1-lob-pc-signal, fix_v5_12_r1: `if corr < 0:` flipped the loadings, the test
# row's PC1 was computed from them and `if corr < 0:` flipped it again, undoing the flip). Two if blocks with the same
# condition that both negate something, where the second negates a value computed between them from one the first
# already negated.
FLIP_MSG = ("{script} line {line}: the sign flip under `if {test}` is applied twice: `{used}` was already flipped at "
            "line {first}, and `{var}` (computed from it at line {at}) is flipped again, which undoes the flip; flip "
            "one object only")


def _negated(stmts) -> set:
    import ast

    out = set()
    for st in stmts:
        for node in ast.walk(st):
            if isinstance(node, ast.Assign) and len(node.targets) == 1:
                t = ast.unparse(node.targets[0])
                src = ast.unparse(node.value).replace(" ", "")
                if src in (f"-{t}", f"{t}*-1", f"-1*{t}", f"{t}*(-1)", f"(-1)*{t}", f"-({t})"):
                    out.add(t)
            elif (isinstance(node, ast.AugAssign) and isinstance(node.op, ast.Mult)
                  and ast.unparse(node.value).replace(" ", "") in ("-1", "(-1)", "-1.0")):
                out.add(ast.unparse(node.target))
    return out


def _double_flip(name: str, src: str) -> list[str]:
    import ast

    try:
        tree = ast.parse(src)
    except SyntaxError:
        return []
    names = lambda e: {ast.unparse(n) for n in ast.walk(e) if isinstance(n, (ast.Name, ast.Attribute, ast.Subscript))}
    flips = [n for n in ast.walk(tree) if isinstance(n, ast.If) and _negated(n.body)]
    assigns = [n for n in ast.walk(tree) if isinstance(n, (ast.Assign, ast.AugAssign, ast.AnnAssign))]
    for i, a in enumerate(flips):
        for b in flips[i + 1:]:
            if ast.unparse(a.test) != ast.unparse(b.test) or b.lineno <= a.end_lineno:
                continue
            fa = _negated(a.body)
            for var in _negated(b.body):
                for asg in assigns:
                    if not a.end_lineno < asg.lineno < b.lineno or asg.value is None:
                        continue
                    target = ast.unparse(asg.targets[0] if isinstance(asg, ast.Assign) else asg.target)
                    if target == var and names(asg.value) & fa:
                        return [FLIP_MSG.format(script=name, line=b.lineno, test=ast.unparse(b.test),
                                                used=sorted(names(asg.value) & fa)[0], first=a.lineno, var=var,
                                                at=asg.lineno)]
    return []

# 6_1: a count of valid observations that is the estimation window (t1-kelly-var-sizing, fix_v5_12_r1:
# num_valid_observations = 750 = the window, 970 rows after cleaning; regime-riskparity-cvar the same). An integer key
# named as a count of observations/rows/days/returns equal to an integer window/lookback/estimation parameter of the
# task, where an input table has more rows, is flagged.
OBS_COUNT = re.compile(r"^(?:num|n|count|number)_(?:\w+_)?(?:obs|observations|rows|days|returns|samples)$|"
                       r"^(?:valid|clean)_(?:obs|observations|rows|days)$", re.I)
WINDOW_PARAM = re.compile(r"window|lookback|estimation|horizon_days|n_obs", re.I)
WINDOW_MSG = ("{file}: {key} = {value} equals the parameter {param} = {value}, while the input has {rows} rows — a "
              "count of valid observations counts the rows left after cleaning, not the estimation window")


def window_count_problems(jsons: dict, task_dir) -> list[str]:
    import pandas as pd

    if task_dir is None:
        return []
    try:
        params = params_json(task_dir) or {}
    except Exception:
        params = {}
    windows = {k: int(v) for k, v in params.items()
               if _is_number(v) and float(v).is_integer() and WINDOW_PARAM.search(str(k))}
    if not windows:
        return []
    rows = []
    for path in input_files(task_dir, record=False):
        if path.suffix.lower() == ".csv":
            try:
                rows.append(len(pd.read_csv(path)))
            except Exception:
                continue
    if not rows:
        return []
    found = []
    for fname, data in jsons.items():
        for path, name, value in _leaves(data):
            if not (_is_number(value) and float(value).is_integer() and OBS_COUNT.match(name)):
                continue
            for param, w in windows.items():
                if int(value) == w and max(rows) > w:
                    found.append(WINDOW_MSG.format(file=fname, key=path, value=int(value), param=param,
                                                   rows=max(rows)))
                    return found
    return found


# 6_1: a GARCH omega in other units than the long-run variance it should give (t1-barrier-garch-var, fix_v5_12_r1:
# fitted on 100 * returns, omega 0.0217 saved next to a long-run variance in decimal units). omega / (1 - persistence)
# against a saved long-run variance off by more than a factor 2 is flagged.
OMEGA_MSG = ("{file}: omega / (1 - persistence) = {implied:.4g} but the long-run variance saved is {lrv:.4g} — "
             "different units (a fit on 100 * returns gives omega / 100^2 in decimal units)")


def omega_unit_problems(jsons: dict) -> list[str]:
    found = []
    for fname, data in jsons.items():
        vals = {name.lower(): value for _, name, value in _leaves(data) if _is_number(value)}
        omega = next((v for k, v in vals.items() if re.search(r"(?:^|_)omega$", k)), None)
        alpha = next((v for k, v in vals.items() if k == "alpha" or ("garch" in k and re.search(r"(?:^|_)alpha", k))),
                     None)
        beta = next((v for k, v in vals.items() if k == "beta" or ("garch" in k and re.search(r"(?:^|_)beta", k))),
                    None)
        pers = next((v for k, v in vals.items() if "persistence" in k), None)
        lrv = next((v for k, v in vals.items() if re.search(r"long_?run_?var|unconditional_?var", k)), None)
        if omega is None or lrv is None or lrv <= 0:
            continue
        p = pers if pers is not None else (alpha + beta if alpha is not None and beta is not None else None)
        if p is None or not 0 < p < 1:
            continue
        implied = omega / (1 - p)
        if not 0.5 < implied / lrv < 2:
            found.append(OMEGA_MSG.format(file=fname, implied=implied, lrv=lrv))
    return found


# 6_1: NaN hidden on the portfolio series instead of cleaned in the inputs (t1-alpha-hedge-strategy, fix_v5_12_r1:
# np.nan_to_num(strategy_returns) zeroed every day a single stock had a NaN; failing sentiment, regime, cta-basel and
# stable-residual runs did the same). A script lint, held once at final_answer.
PORTFOLIO_SERIES = re.compile(r"strat|portf|port_|pnl|equity|wealth|net_ret|daily_ret|ret_series|returns_list", re.I)
NAN_MSG = ("{script} line {line}: {call} masks NaN in the portfolio series — one NaN asset then zeroes or drops the "
           "whole day; clean the input returns per asset first (the task's rule, else fillna(0) or ffill)")


def _nan_on_portfolio(name: str, src: str) -> list[str]:
    import ast

    try:
        tree = ast.parse(src)
    except SyntaxError:
        return []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = ast.unparse(node.func)
        if func.endswith("nan_to_num") and node.args and PORTFOLIO_SERIES.search(ast.unparse(node.args[0])):
            return [NAN_MSG.format(script=name, line=node.lineno, call=f"nan_to_num({ast.unparse(node.args[0])})")]
        if func.endswith(".fillna") and isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name):
            target = ast.unparse(node.func.value)  # 6_2: a series variable itself, not x.pct_change().fillna(0)
            if PORTFOLIO_SERIES.search(target) and not re.search(r"weight|w_|position", target, re.I):
                return [NAN_MSG.format(script=name, line=node.lineno, call=f"{target}.fillna(...)")]
    return []

# 6_1: keys named otherwise than the task's own list (t1-copula-sampling-rank-correlation, fix61_v6_1_r1 and
# b1_v5_4_r1: the task keys results by `gaussian`, `student_t`, `clayton`, `gumbel`, `frank`; the helper's family name
# "t" was saved). A backticked list of 3+ names in the task; an object whose keys include at least 2 of them, miss
# others and carry keys outside the list is flagged.
NAME_LIST = re.compile(r"`[A-Za-z_][\w\-]*`(?:\s*(?:,|\bor\b|\band\b)\s*`[A-Za-z_][\w\-]*`){2,}")
LISTED_MSG = ("{file}: {where}keys {missing} the task lists are missing, and {extra} are not in its list ({listed}) — "
              "name them exactly as the task does")


def listed_key_problems(jsons: dict, instruction: str) -> list[str]:
    lists = [re.findall(r"`([^`]+)`", m.group(0)) for m in NAME_LIST.finditer(instruction)]
    if not lists:
        return []
    found = []
    for fname, data in jsons.items():
        for where, obj in _dicts(data):
            keys = {str(k) for k in obj}
            for names in lists:
                have = keys & set(names)
                missing = [n for n in names if n not in keys]
                extra = sorted(keys - set(names))
                if (len(have) >= 2 and len(have) * 2 >= len(names) and missing and extra
                        and len(extra) <= len(missing)):  # the object is the listed set, a name or two off
                    found.append(LISTED_MSG.format(file=fname, where=f"{where}: " if where else "",
                                                   missing=_keys(missing), extra=_keys(extra),
                                                   listed=", ".join(names)))
                    break
            if found and found[-1].startswith(f"{fname}:"):
                break
    return found


# 6_11: a JSON object the task gives "exactly these keys" for (a ```json example, a bullet list of `key` lines or the
# backticked names after the phrase) has keys outside the list or misses some. Only an explicit "exactly/only these
# keys" or "no other keys" is read; an example with "..." or a <placeholder> key is not a complete list.
EXACT_KEYS = re.compile(r"\b(?:exactly|only)\s+(?:these|the\s+following)\s+(?:top[- ]level\s+)?(?:keys|fields)\b|"
                        r"\bno\s+(?:other|extra|additional)\s+(?:keys|fields)\b", re.I)
KEY_TOKEN = re.compile(r"`([A-Za-z_][\w.\-]*(?:(?:\{[\w, ]+\}|<\w+>)[\w.\-]*)*)`")
EXACT_KEYS_MSG = ("{file}: {where}{extra}{sep}{missing} — save exactly the keys the task lists ({n}: {listed})")


def _key_pattern(token: str) -> re.Pattern:
    parts = re.split(r"(\{[\w, ]+\}|<\w+>)", token)
    rx = ""
    for part in parts:
        if part.startswith("{"):
            rx += "(?:" + "|".join(re.escape(v.strip()) for v in part[1:-1].split(",")) + ")"
        elif part.startswith("<"):
            rx += r"[A-Za-z0-9_.\-]+"
        else:
            rx += re.escape(part)
    return re.compile(rx + "$")


def _expand(token: str) -> list[str]:
    """The literal keys a token stands for (n_{a,b} -> n_a, n_b); [] when it holds a <placeholder>."""
    if "<" in token:
        return []
    out = [""]
    for part in re.split(r"(\{[\w, ]+\})", token):
        values = [v.strip() for v in part[1:-1].split(",")] if part.startswith("{") else [part]
        out = [o + v for o in out for v in values]
    return out


def exact_key_specs(instruction: str, jsons: dict) -> list[tuple[str, str | None, list[str]]]:
    """(file, object key or None for the top level, key tokens) for each "exactly these keys" statement."""
    outputs = [n for n in jsons]
    starts, owners = _attribution(instruction, outputs)
    specs = []
    for m in EXACT_KEYS.finditer(instruction):
        fname = _owner(m.start(), starts, owners)
        if fname is None:
            continue
        line_start = instruction.rfind("\n", 0, m.start()) + 1
        sentence_start = max(line_start, instruction.rfind(". ", 0, m.start()) + 1)
        before = instruction[sentence_start:m.start()]
        para_end = instruction.find("\n\n", m.end())
        para_end = len(instruction) if para_end < 0 else para_end
        rest = instruction[m.end():para_end]
        sentence = re.split(r"\.(?:\s|$)", rest, maxsplit=1)[0]
        tokens = KEY_TOKEN.findall(sentence)
        if len(tokens) < 2:
            tokens = []
            after = instruction[para_end:].lstrip("\n")
            block = re.match(r"```json[ \t]*\n(.*?)```", after, re.S)
            bullets = re.match(r"(?:[ \t]*[-*][ \t]+`[^`\n]+`[^\n]*\n?)+", after)
            if block and rest.rstrip().endswith(":") and not re.search(r"\.\.\.|…", block.group(1)):
                value = _lenient_json(block.group(1))
                if isinstance(value, dict) and not any(WILD_KEY.fullmatch(str(k)) for k in value):
                    tokens = [str(k) for k in value]
            elif bullets and rest.rstrip().endswith(":"):
                tokens = [re.match(r"[ \t]*[-*][ \t]+`([^`\n]+)`", ln).group(1)
                          for ln in bullets.group(0).splitlines() if ln.strip()]
        if len(tokens) < 2 or not all(KEY_TOKEN.fullmatch(f"`{t}`") for t in tokens):
            continue
        owner_key = KEY_TOKEN.findall(before)
        target = owner_key[-1] if owner_key and owner_key[-1] not in tokens and "." not in owner_key[-1] else None
        specs.append((fname, target, tokens))
    return specs


def exact_key_problems(jsons: dict, instruction: str) -> list[str]:
    found = []
    for fname, target, tokens in exact_key_specs(instruction, jsons):
        data = jsons.get(fname)
        if target is None:
            objects = [("", data)]
        else:
            objects = [(w, o[target]) for w, o in _dicts(data) if isinstance(o.get(target), dict)][:1]
            objects = [((f"{w}." if w else "") + target, o) for w, o in objects]
        patterns = [_key_pattern(t) for t in tokens]
        for where, obj in objects:
            if not isinstance(obj, dict):
                continue
            keys = [str(k) for k in obj]
            extra = [k for k in keys if not any(p.match(k) for p in patterns)]
            missing = [lit for t in tokens for lit in _expand(t) if lit not in keys]
            missing += [t for t in tokens if "<" in t and not any(_key_pattern(t).match(k) for k in keys)]
            if not extra and not missing:
                continue
            if len(keys) - len(extra) < max(1, len(tokens) // 2):
                continue  # not the object the list describes
            found.append(EXACT_KEYS_MSG.format(
                file=fname, where=f"{where}: " if where else "",
                extra=f"key(s) {_keys(extra)} are not in the task's list" if extra else "",
                sep="; " if extra and missing else "",
                missing=f"key(s) {_keys(missing)} are missing" if missing else "",
                n=len(tokens), listed=", ".join(tokens[:8]) + (", ..." if len(tokens) > 8 else "")))
    return found


# 6_11: keys of a variant the task did not ask for (t1-residual-momentum, full68_v6_8_r1: fmb_results.json lists
# `n_months_model_{a,b,c}` but `avg_beta_model_c_<signal>` only for model c; the run also saved avg_beta_model_a_* and
# _b_* and failed "no extras"). In the key list of a JSON file's section, a key that fixes one value of a {a,b,c}
# group the same list expands elsewhere (after the same word) does not cover the group's other values.
VARIANT_MSG = ("{file}: key(s) {extra} are not in the task's key list — it names {token} for {value} only, not for "
               "each of {group}; save only the keys the task lists")


def variant_key_problems(jsons: dict, instruction: str) -> list[str]:
    outputs = [n for n in jsons if isinstance(jsons[n], dict)]
    if not outputs or "{" not in instruction:
        return []
    starts, owners = _attribution(instruction, outputs)
    tokens: dict[str, list[str]] = {}
    fenced = CODE_FENCE.sub(lambda f: re.sub(r"[^\n]", " ", f.group(0)), instruction)
    for m in KEY_TOKEN.finditer(fenced):
        fname = _owner(m.start(), starts, owners)
        if fname is not None and m.group(1) not in tokens.setdefault(fname, []):
            tokens[fname].append(m.group(1))
    found = []
    for fname, toks in tokens.items():
        groups = []  # (word before the brace, values)
        for t in toks:
            for g in re.finditer(r"([A-Za-z0-9]+)_\{([\w, ]+)\}", t):
                values = [v.strip() for v in g.group(2).split(",")]
                if len(values) >= 2:
                    groups.append((g.group(1), values))
        if not groups:
            continue
        patterns = [_key_pattern(t) for t in toks]
        keys = [str(k) for k in jsons[fname]]
        if not any(p.match(k) for p in patterns for k in keys):
            continue
        for t in toks:
            for word, values in groups:
                for v in values:
                    for hit in re.finditer(r"(?<![A-Za-z0-9])%s_%s(?=_|$)" % (re.escape(word), re.escape(v)), t):
                        others = [w for w in values if w != v]
                        variants = [_key_pattern(t[:hit.start()] + f"{word}_{w}" + t[hit.end():]) for w in others]
                        extra = [k for k in keys if any(p.match(k) for p in variants)
                                 and not any(p.match(k) for p in patterns)]
                        if extra:
                            found.append(VARIANT_MSG.format(file=fname, extra=_keys(extra), token=t,
                                                            value=f"{word}_{v}", group=", ".join(values)))
                            break
                    if found and found[-1].startswith(f"{fname}:"):
                        break
                if found and found[-1].startswith(f"{fname}:"):
                    break
            if found and found[-1].startswith(f"{fname}:"):
                break
    return found


def _all_numbers(value, where=""):
    """(path, name, number) for every number, list members included (_leaves skips scalars inside lists)."""
    if isinstance(value, dict):
        for k, inner in value.items():
            yield from _all_numbers(inner, f"{where}.{k}" if where else str(k))
    elif isinstance(value, list):
        for i, inner in enumerate(value[:500]):
            yield from _all_numbers(inner, f"{where}[{i}]")
    elif _is_number(value):
        yield where, re.split(r"[.\[]", where)[-1].rstrip("]") if where else "", value

# 6_2: script lints that need the task text or the saved keys. Each traces a saved key back through the script's
# assignments (_closure) or reads its patterns; all hold final_answer (solve.py). Found by the diagnosis of
# fix_v5_12_r1; each fired on failing runs only (0 of 193 passing runs with scripts).
def _assigns(tree) -> dict:
    """name -> value nodes assigned to it (tuple unpacking, augmented assignment, .append/.update, for targets)."""
    import ast

    found: dict = {}

    def add(target, value):
        if isinstance(target, ast.Name):
            found.setdefault(target.id, []).append(value)
        elif isinstance(target, (ast.Tuple, ast.List)):
            for e in target.elts:
                add(e, value)
        elif isinstance(target, (ast.Subscript, ast.Attribute)):
            base = target
            while isinstance(base, (ast.Subscript, ast.Attribute)):
                base = base.value
            if isinstance(base, ast.Name):
                found.setdefault(base.id, []).append(value)

    for n in ast.walk(tree):
        if isinstance(n, ast.Assign):
            for t in n.targets:
                add(t, n.value)
        elif isinstance(n, (ast.AugAssign, ast.AnnAssign)) and n.value is not None:
            add(n.target, n.value)
        elif (isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
              and n.func.attr in ("append", "extend", "update", "insert", "setdefault") and n.args):
            add(n.func.value, n.args[-1])
        elif isinstance(n, ast.For):
            add(n.target, n.iter)
    return found


def _closure(nodes, assigned: dict, functions: dict, depth: int = 6) -> list:
    import ast

    seen_names, seen_funcs, out, frontier = set(), set(), list(nodes), list(nodes)
    for _ in range(depth):
        nxt = []
        for node in frontier:
            for n in ast.walk(node):
                if isinstance(n, ast.Name) and n.id not in seen_names:
                    seen_names.add(n.id)
                    nxt += assigned.get(n.id, [])
                if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in functions \
                        and n.func.id not in seen_funcs:
                    seen_funcs.add(n.func.id)
                    nxt.append(functions[n.func.id])
        out += nxt
        frontier = nxt
    return out


def _key_values(tree, key: str) -> list:
    """Value nodes saved under a string key: {"key": X}, {"key": {"value": X}} or obj["key"] = X."""
    import ast

    vals = []
    for n in ast.walk(tree):
        if isinstance(n, ast.Dict):
            for k, v in zip(n.keys, n.values):
                if isinstance(k, ast.Constant) and k.value == key:
                    if isinstance(v, ast.Dict):
                        vals += [v2 for k2, v2 in zip(v.keys, v.values)
                                 if isinstance(k2, ast.Constant) and k2.value == "value"]
                    else:
                        vals.append(v)
        if isinstance(n, ast.Assign):
            for t in n.targets:
                if isinstance(t, ast.Subscript) and isinstance(t.slice, ast.Constant) and t.slice.value == key:
                    vals.append(n.value)
    return vals


# (a) a key named as VaR whose saved value traces to no quantile, z-score or confidence level: a variance saved under
# a VaR name (t1-kelly-var-sizing portfolio_var_full = f' S f; t1-barrier-garch-var portfolio_var = n^2 var).
QUANT_TEXT = re.compile(r"ppf|isf|quantile|percentile|var_es|historical_var|normal_var|student_t_var|gpd_var|"
                        r"cornish|confidence|conf_level|\bz\b|\bz_\w+|\w+_z\b|zscore|z_score|zq|\bvar_\w+\(|\w+_var\(|"
                        r"searchsorted|cdf|alpha|level",
                        re.I)
NOT_VAR_KEY = re.compile(r"(?:^|_)(?:wealth|drawdown|sharpe|sortino|returns?|terminal|median|mean|p\d+|vol|volatility|"
                         r"leverage|pct|percent|share|scale|factor|contrib\w*|ratio|breach\w*|exceed\w*|count|n|num|"
                         r"test|pvalue|p|limit|budget|weight\w*|model|method|backtest|kupiec|christoffersen|marginal|"
                         r"component|incremental|diff|error|err|rmse)(?:_|$)", re.I)
VAR_KEY_MSG = ("{script}: the saved {key} traces to no quantile, z-score or confidence level — in a VaR task a key "
               "named var is Value-at-Risk (z sigma x position, or a loss quantile), not a variance")
# (b) a rolling statistic lagged with shift(1) and then read at [t - 1] (t1-alpha-hedge-strategy: the signal window
# ended two days back).
DOUBLE_LAG_MSG = ("{script}: {expr} reads a rolling statistic already lagged with shift(1) at [t - 1] — a double lag; "
                  "lag once (either shift(1) or the [t - 1] read)")
# (c) a hand-written barrier closed form while helpers.options.barrier is never used (t1-barrier-garch-var: the
# reflection term (S/B)^(2 lambda) C(B, K) in place of (B/S)^(2 lambda) C(B^2/S, K)).
BARRIER_TASK = re.compile(r"barrier|knock|down-and-out|up-and-out|down-and-in|up-and-in", re.I)
OWN_BARRIER_MSG = ("{script}: own barrier closed form {names} — price it with helpers.options.barrier (tested; "
                   "binary_barrier for a digital) and keep your function only as a cross-check")
# (d) a Sharpe ratio that subtracts a risk-free rate where the task says not to (t1-kelly-var-sizing).
NO_RF = re.compile(r"(?:not|never)\s+subtract\w*\s+(?:the\s+)?risk[- ]free|zero\s+risk[- ]free|risk[- ]free\s+"
                   r"(?:rate\s+)?(?:of\s+)?(?:zero|0(?:\.0+)?\b)|without\s+subtracting\s+(?:the\s+)?risk[- ]free", re.I)
RF_NAME = re.compile(r"\brf\w*|risk_?free\w*|r_f\b|\w+_rf\b", re.I)
RF_MSG = ("{script}: the saved {key} subtracts {rf}, but the task says not to subtract the risk-free rate; use the "
          "returns as they are")


DDOF_PCA_MSG = ("{script}: z-scores with ddof=1 before PCA, while the task gives no ddof — z-normalising for a PCA "
                "is scikit-learn's StandardScaler, ddof=0 (helpers.regression.pca(X, standardize=True, ddof=0))")


def _string_keys(tree) -> set:
    import ast

    return {n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)
            and re.fullmatch(r"[A-Za-z_]\w*", n.value)}


def task_script_problems(scripts, instruction: str) -> list[str]:
    """Lints (a)-(d) above over the agent's scripts (paths)."""
    import ast

    trees = []
    for path in scripts:
        try:
            trees.append((pathlib.Path(path).name, ast.parse(pathlib.Path(path).read_text(encoding="utf-8",
                                                                                         errors="replace"))))
        except (OSError, SyntaxError, ValueError):
            continue
    if not trees:
        return []
    flat = " ".join(instruction.split())
    found = []
    for name, tree in trees:
        assigned = _assigns(tree)
        functions = {n.name: n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
        keys = _string_keys(tree)
        if RISK_TASK.search(instruction):  # (a)
            for key in sorted(keys):
                if "var" not in key.lower().split("_") or NOT_VAR_KEY.search(key.lower()):
                    continue
                vals = _key_values(tree, key)
                if not vals:
                    continue
                text = "\n".join(ast.unparse(n) for n in _closure(vals, assigned, functions))
                if not QUANT_TEXT.search(text):
                    found.append(VAR_KEY_MSG.format(script=name, key=key))
                    break
        lagged = {v for v, nodes in assigned.items() for node in nodes  # (b)
                  if re.search(r"\.rolling\(|\.ewm\(", ast.unparse(node))
                  and re.search(r"\.shift\((?:1|periods=1)?\)", ast.unparse(node))}
        changed = bool(lagged)
        while changed:
            changed = False
            for v, nodes in assigned.items():
                if v not in lagged and any(isinstance(x, ast.Name) and x.id in lagged
                                           for node in nodes for x in ast.walk(node)):
                    lagged.add(v)
                    changed = True
        for n in ast.walk(tree) if lagged else []:
            if isinstance(n, ast.Subscript):
                base = n.value.value if isinstance(n.value, ast.Attribute) and n.value.attr in ("iloc", "loc") \
                    else n.value
                index = n.slice.elts[0] if isinstance(n.slice, ast.Tuple) and n.slice.elts else n.slice
                if (isinstance(base, ast.Name) and base.id in lagged and isinstance(index, ast.BinOp)
                        and isinstance(index.op, ast.Sub) and isinstance(index.right, ast.Constant)
                        and index.right.value == 1):
                    found.append(DOUBLE_LAG_MSG.format(script=name, expr=ast.unparse(n)))
                    break
        if False and NO_RF.search(flat):  # (d) 6_3: off, it flagged a passing kelly run (fix62_v6_2_r2)
            for key in sorted(k for k in keys if "sharpe" in k.lower()):
                hit = None
                for node in _closure(_key_values(tree, key), assigned, functions, depth=3):
                    for x in ast.walk(node):
                        if isinstance(x, ast.BinOp) and isinstance(x.op, ast.Sub) and RF_NAME.search(ast.unparse(x.right)):
                            hit = ast.unparse(x.right)
                            break
                    if hit:
                        break
                if hit:
                    found.append(RF_MSG.format(script=name, key=key, rf=hit))
                    break
    # (e) 6_5: z-scores with ddof=1 before a PCA where the task states no ddof (t1-lob-pc-signal: every ddof=1 run
    # failed, the passing ones used ddof=0 as scikit-learn's StandardScaler does)
    if not re.search(r"ddof|sample standard deviation|n\s*-\s*1|unbiased|bessel", instruction, re.I):
        for name, tree in trees:
            src = ast.unparse(tree)
            if re.search(r"PCA\(|pca\(|\.svd\(|eigh?\(", src) and re.search(r"\.std\([^)]*ddof\s*=\s*1", src):
                found.append(DDOF_PCA_MSG.format(script=name))
                break
    if BARRIER_TASK.search(instruction):  # (c)
        sources = "\n".join(ast.unparse(t) for _, t in trees)
        if not re.search(r"helpers\.options|options\.barrier|\bbarrier\(", sources):
            names = sorted({fn.name for _, t in trees for fn in ast.walk(t) if isinstance(fn, ast.FunctionDef)
                            and re.search(r"barrier|down_?and_?out|down_?out|up_?and_?out|up_?out|knock|"
                                          r"^(?:do|di|uo|ui)_", fn.name, re.I)
                            and not re.search(r"random|rng|simulat|mc_|paths", ast.unparse(fn), re.I)
                            and not re.search(r"mc|sim", fn.name, re.I)})
            if names:
                found.append(OWN_BARRIER_MSG.format(script=trees[0][0], names=names))
    return found[:2]

# 6_2: a price column with a few rows exactly 0 among positive prices (t1-asian-option-levy-curran, fix61_v6_1_r2:
# levy_arith = 0.0 in one row of the price grid; a failed branch left its default). Price-named columns only (price,
# premium, levy, value), never payoffs, intrinsic values, barrier, digital or knock-out prices (0 is a real price).
PRICE_COLUMN = re.compile(r"price|levy|(?:^|_)value(?:$|_)", re.I)  # not premium: often a difference (BAW)
PARAM_COLUMN = re.compile(r"^(?:k|s|s0|t|f|r|q|tau)$|strike|spot|moneyness|maturity|expiry|tenor|sigma|vol|rate|"
                          r"forward|barrier|level|std|err|se$|weight|corr|rho|kappa|theta|lambda|^t_|_t$", re.I)
NOT_PRICE_COLUMN = re.compile(r"payoff|intrinsic|knock|barrier|digital|binary|cash_or|asset_or|_ko|ko_|_out|out_|"
                              r"error|diff|pnl|change|count|flag|n_|rank|date|time", re.I)
ZERO_PRICE_MSG = ("{file}: {col} is exactly 0 in {k} of {n} rows while the others are positive (row {row}) — a "
                  "pricing branch that returned its default? compute it for every row")


def zero_price_problems(frames: dict) -> list[str]:
    import pandas as pd

    found = []
    for fname, frame in frames.items():
        for col in frame.columns:
            name = str(col)
            if not PRICE_COLUMN.search(name) or NOT_PRICE_COLUMN.search(name):
                continue
            values = pd.to_numeric(frame[col], errors="coerce")
            usable = values.dropna()
            if len(usable) < 5 or (usable < 0).any():
                continue
            zeros = usable[usable == 0]
            if not 0 < len(zeros) <= 0.5 * len(usable):  # 6 of 18 in the asian run
                continue
            # another method prices the same rows clearly above 0 (a deep out-of-the-money 0 has no such sibling)
            typical = float(usable[usable > 0].median())
            others = {}
            for c in frame.columns:  # other prices: non-integer numbers on the same scale (not K, T or counts)
                if c == col or NOT_PRICE_COLUMN.search(str(c)) or PARAM_COLUMN.search(str(c)):
                    continue
                v = pd.to_numeric(frame[c], errors="coerce")
                pos = v[v > 0]
                if len(pos) and not (v.dropna() % 1 == 0).all() and typical / 10 <= pos.median() <= typical * 10:
                    others[c] = v
            others = pd.DataFrame(others)
            if others.empty:
                continue
            clear = (others.loc[zeros.index] > 0.01 * typical).any(axis=1)
            if clear.any():
                found.append(ZERO_PRICE_MSG.format(file=fname, col=col, k=len(zeros), n=len(usable),
                                                   row=int(clear[clear].index[0])))
                break
    return found

# 6_3: an output column named like a text id column of an input table, none of whose values occur in that input
# column (t1-form4-cross-sectional-sale-pressure, b1_v5_4_r1: filing_id saved as form4_iot where the input's
# filing_id column holds iot; joins on the id then match nothing). Text columns only (not numbers or dates).
INPUT_KEY_MSG = ("{file}: column {col} holds {saved} but the input {input} has {col} values such as {examples} — "
                 "none match; keep ids in the input's own form")


def _dateish(values) -> bool:
    head = values.astype(str).head(20)
    return len(head) > 0 and head.str.match(r"^\d{4}-?\d{2}-?\d{2}|^\d{1,2}[/-]").mean() > 0.5


def input_key_problems(frames: dict, task_dir) -> list[str]:
    import pandas as pd

    if task_dir is None or not frames:
        return []
    columns: dict[str, tuple[str, set]] = {}
    for path in input_files(task_dir, record=False):
        if path.suffix.lower() not in (".csv", ".tsv"):
            continue
        try:
            table = pd.read_csv(path, sep="\t" if path.suffix.lower() == ".tsv" else ",", dtype=str, nrows=200000)
        except Exception:
            continue
        for col in table.columns:
            vals = table[col].dropna().str.strip()
            if len(vals) == 0 or _dateish(vals) or pd.to_numeric(vals, errors="coerce").notna().mean() > 0.5:
                continue
            columns.setdefault(col, (path.name, set()))[1].update(vals.unique())
    found = []
    for fname, frame in frames.items():
        for col in frame.columns:
            if col not in columns:
                continue
            saved = {str(v).strip() for v in frame[col].dropna()} - {""}
            if not saved or pd.to_numeric(pd.Series(sorted(saved)), errors="coerce").notna().mean() > 0.5:
                continue
            source, known = columns[col]
            if not saved & known:
                found.append(INPUT_KEY_MSG.format(file=fname, col=col, saved=_keys(sorted(saved)[:3]), input=source,
                                                  examples=_keys(sorted(known)[:3])))
                break
    return found

# 6_3: GARCH(1,1) alpha and beta saved exactly at the arch package's start grid (t1-cta-basel-capital, 13 failing
# runs, and one barrier-garch-var run: arch_model(..., rescale=False).fit() on raw returns stopped at alpha 0.1,
# beta 0.88 with no warning). The start grid: alpha in {0.01, 0.05, 0.1, 0.2}, beta = persistence - alpha with
# persistence in {0.5, 0.7, 0.9, 0.98, 0.99}.
GARCH_START = {(a, round(p - a, 10)) for a in (0.01, 0.05, 0.1, 0.2) for p in (0.5, 0.7, 0.9, 0.98, 0.99)}
GARCH_START_MSG = ("{file}: GARCH alpha = {alpha} and beta = {beta} are the optimizer's start values — the fit never "
                   "moved (raw decimal returns); refit on returns x 100 and convert omega back (/ 100^2)")


def garch_start_problems(jsons: dict) -> list[str]:
    found = []
    for fname, data in jsons.items():
        for where, obj in _dicts(data):
            vals = {str(k).lower(): (v.get("value") if isinstance(v, dict) else v) for k, v in obj.items()}
            alpha = next((v for k, v in vals.items() if _is_number(v) and re.fullmatch(r"(?:garch_)?alpha(?:_?1)?", k)),
                         None)
            beta = next((v for k, v in vals.items() if _is_number(v) and re.fullmatch(r"(?:garch_)?beta(?:_?1)?", k)),
                        None)
            if alpha is None or beta is None:
                continue
            if any(abs(alpha - a) < 1e-9 and abs(beta - b) < 1e-9 for a, b in GARCH_START):
                found.append(GARCH_START_MSG.format(file=fname, alpha=alpha, beta=beta))
                break
    return found


# 6_3: a rolling window with min_periods=1 (t1-sentiment-factor-alpha: "mean of the previous N aggregates" averaged
# 1..N-1 values on the first days, adding 4 signal days). A script lint, held at final_answer.
MIN_PERIODS_MSG = ("{script} line {line}: rolling(...) with min_periods=1 averages fewer than the window's values at "
                   "the start; a statistic of the previous N needs N values (keep the default min_periods)")


def _min_periods_one(name: str, src: str) -> list[str]:
    import ast

    try:
        tree = ast.parse(src)
    except SyntaxError:
        return []
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "rolling"):
            continue
        for k in node.keywords:
            if k.arg == "min_periods" and isinstance(k.value, ast.Constant) and k.value.value == 1:
                window = node.args[0] if node.args else next((x.value for x in node.keywords if x.arg == "window"),
                                                              None)
                if isinstance(window, ast.Constant) and window.value == 1:
                    continue
                return [MIN_PERIODS_MSG.format(script=name, line=node.lineno)]
    return []

# 6_5: an object the task leaves open (`"key": <object>`) keyed by copies of another output's summary keys
# (t1-option-put-call-parity-forward-audit: 13 failing runs keyed exclusion_counts by excluded_stale_count, ...; every
# passing run used the task's own category labels). A saved object of 2+ keys whose keys are all top-level keys of
# another saved JSON file is flagged.
OBJECT_PLACEHOLDER = re.compile(r'"(\w+)"\s*:\s*(?:\{\s*"value"\s*:\s*)?<\s*(?:object|dict|mapping)[^>]*>', re.I)
OBJECT_KEYS_MSG = ("{file}: {key} is keyed by {other}'s summary key names ({keys}) — key it by the task's own "
                   "category labels (the names its text defines, without the shared prefix or suffix)")


def object_key_problems(jsons: dict, instruction: str) -> list[str]:
    keys = set(OBJECT_PLACEHOLDER.findall(instruction))
    if not keys:
        return []

    def find(value, key):
        if isinstance(value, dict):
            for k, v in value.items():
                if k == key:
                    yield v
                yield from find(v, key)
        elif isinstance(value, list):
            for v in value[:200]:
                yield from find(v, key)

    found = []
    for fname, data in jsons.items():
        for key in sorted(keys):
            for value in find(data, key):
                if isinstance(value, dict) and set(value) == {"value"}:
                    value = value["value"]
                if not isinstance(value, dict) or len(value) < 2:
                    continue
                for other, odata in jsons.items():
                    if isinstance(odata, dict) and odata is not value and set(value) <= set(odata):
                        found.append(OBJECT_KEYS_MSG.format(file=fname, key=key, other=other,
                                                            keys=_keys(sorted(value)[:4])))
                        return found
    return found

# 6_5: a resampling p-value counted with an exact |stat*| >= |stat_obs| (t1-fomc-tone-event-study: the identity sign
# vector's refit landed a few ulps below |beta| and was dropped; p off by 1/8192). Lint held at final_answer.

RESAMPLE_MARK = re.compile(r"product\(\s*\[\s*-1|product\(\s*\(\s*-1|\[\s*-1(\.0)?\s*,\s*1(\.0)?\s*\]\s*,\s*repeat|"
                      r"permutation|shuffle|sign_?flip|wild|bootstrap|rademacher", re.I)
RESAMPLE_TIE_MSG = ("{script}: the resampling p-value compares {expr} with no tolerance. The identity draw (all signs +1 / "
       "original order) equals the observed statistic in exact arithmetic, so '>=' must count it, but float noise "
       "can make it a few ulps smaller. Compare with a relative tolerance, e.g. abs(stat_star) >= abs(stat_obs) - "
       "1e-9 * max(1.0, abs(stat_obs)), and print how many draws fall inside that band.")

def _tie_tie_has_abs(node):
    for n in ast.walk(node):
        if isinstance(n, ast.Call):
            f = n.func
            name = f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", "")
            if name in ("abs", "fabs", "absolute"):
                return True
    return False

def _tie_tie_has_tol(node):
    for n in ast.walk(node):
        if isinstance(n, ast.Constant) and isinstance(n.value, float) and 0 < abs(n.value) < 1e-3:
            return True
        if isinstance(n, ast.Name) and re.search(r"tol|eps", n.id, re.I):
            return True
    return False

def _resample_tie(name: str, src: str) -> list[str]:
    import ast

    try:
        tree = ast.parse(src)
    except (SyntaxError, ValueError):
        return []
    if not RESAMPLE_MARK.search(src):
        return []
    if True:
        for n in ast.walk(tree):
            if (isinstance(n, ast.Compare) and len(n.ops) == 1 and isinstance(n.ops[0], (ast.GtE, ast.LtE, ast.Gt, ast.Lt))
                    and _tie_tie_has_abs(n.left) and _tie_tie_has_abs(n.comparators[0]) and not _tie_tie_has_tol(n)):
                return [RESAMPLE_TIE_MSG.format(script=name, expr=ast.unparse(n))]
    return []

# 6_5: a square rate (generator) matrix whose rows do not sum to 0 (t1-credit-migration-matrix, failed42_v6_2_r1:
# Q[i,i] = -sum(Q[i,:]) took the diagonal into its own sum). And a JSON snapshot of one table row that disagrees with
# that row of a saved CSV (t1-binance-btc-participation-tca: checkpoint remaining_qty before the fill, fills.csv after).
# Both found by the diagnosis of failed42_v6_2_r1; 0 of 352 passing outputs flagged.
def _gen_decimals(values):
    import numpy as np

    """Smallest d (<= 12) with every value equal to itself rounded to d places."""
    for d in range(13):
        if np.allclose(values, np.round(values, d), rtol=0, atol=1e-12):
            return d
    return 12


def generator_problems(out: pathlib.Path) -> list[str]:
    import numpy as np
    import pandas as pd

    found = []
    for path in sorted(out.rglob("*.csv")):
        try:
            f = pd.read_csv(path)
        except Exception:
            continue
        if f.shape[1] < 3 or f.shape[0] != f.shape[1] - 1:
            continue
        labels = [str(x) for x in f.iloc[:, 0]]
        if labels != [str(c) for c in f.columns[1:]]:
            continue
        m = f.iloc[:, 1:].apply(pd.to_numeric, errors="coerce")
        if m.isna().any().any():
            continue
        a = m.to_numpy(float)
        n = a.shape[0]
        dec = max(_gen_decimals(a.ravel()), 0)
        tol = n * 0.5 * 10 ** -dec + 1e-9 if dec < 12 else 1e-9
        diag = np.diag(a)
        off = a[~np.eye(n, dtype=bool)]
        if not (np.all(diag <= tol) and np.any(diag < -tol) and np.all(off >= -tol)):
            continue
        sums = a.sum(axis=1)
        bad = np.where(np.abs(sums) > max(tol, 1e-4))[0]
        if len(bad):
            i = bad[np.argmax(np.abs(sums[bad]))]
            found.append(f"{path.name}: row {labels[i]} sums to {sums[i]:.6g} ({len(bad)} of {n} rows are off 0), "
                         "but a generator (rate) matrix has rows that sum to 0: set each diagonal entry to minus the "
                         "sum of that row's OFF-diagonal entries (leave the diagonal itself out of the sum)")
    return found


SNAPSHOT_KEY = re.compile(r"^([A-Za-z][A-Za-z]*)_(\d+)$")


def _cp_walk(obj, path=""):
    if isinstance(obj, dict):
        for k, v in obj.items():
            p = f"{path}.{k}" if path else str(k)
            yield p, k, v
            yield from _cp_walk(v, p)
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from _cp_walk(v, f"{path}[{i}]")


def _cp_scalar(v):
    if isinstance(v, dict) and set(v) == {"value"}:
        v = v["value"]
    return v if isinstance(v, (int, float, str, bool)) or v is None else ...


def _cp_num(x):
    if isinstance(x, bool):
        return None
    if isinstance(x, (int, float)):
        return float(x)
    try:
        return float(str(x))
    except ValueError:
        return None


def checkpoint_problems(out: pathlib.Path) -> list[str]:
    import json

    import pandas as pd

    raw = {}
    for p in sorted(out.rglob("*.csv")):
        try:
            raw[p.name] = pd.read_csv(p, dtype=str, keep_default_na=False)
        except Exception:
            pass
    if not raw:
        return []
    found = []
    for jp in sorted(out.rglob("*.json")):
        if jp.name in ("reward.json", "pytest_report.json"):
            continue
        try:
            data = json.loads(jp.read_text(encoding="utf-8"))
        except Exception:
            continue
        for path, key, val in _cp_walk(data):
            m = SNAPSHOT_KEY.match(str(key))
            if not m or not isinstance(val, dict):
                continue
            word, k = m.group(1), int(m.group(2))
            fields = {f: _cp_scalar(v) for f, v in val.items()}
            fields = {f: v for f, v in fields.items() if v is not ... and v is not None}
            if not fields:
                continue
            for cname, frame in raw.items():
                idx = next((c for c in (f"{word}_index", word) if c in frame.columns), None)
                if idx is None:
                    continue
                rows = frame[frame[idx].str.strip() == str(k)]
                if len(rows) != 1:
                    continue
                row = rows.iloc[0]
                for f, v in fields.items():
                    if f not in frame.columns or f == idx:
                        continue
                    cell = row[f].strip()
                    if cell == "" :
                        continue
                    a, b = _cp_num(v), _cp_num(cell)
                    if a is not None and b is not None:
                        dec = len(cell.split(".")[1]) if "." in cell and "e" not in cell.lower() else 12
                        tol = 1e-6 + 0.5 * 10 ** -dec
                        if abs(a - b) > tol * max(1.0, 1e-9 * abs(b)):
                            found.append(f"{jp.name}: {path}.{f} is {v}, but {cname} row {idx}={k} has {f} {cell}: "
                                         "a snapshot of a table row must report the same value as that row")
                    elif isinstance(v, bool) or isinstance(v, str):
                        if str(v).strip().lower() != cell.lower():
                            found.append(f"{jp.name}: {path}.{f} is {v!r}, but {cname} row {idx}={k} has {f} "
                                         f"{cell!r}: a snapshot of a table row must report the same value as that row")
    return found

# 6_5: three more script lints from the diagnosis of failed42_v6_2_r1 (0 of 227 passing runs with scripts flagged).
# L4 arch_model on raw decimal returns (t1-barrier-garch-var; cta-basel and structured-note runs too): the optimizer
# barely leaves its start values. L5 a variable named annualized assigned from std/var with no annualization factor
# (barrier-garch: vol-of-vol never annualized). L1 the script reads a params cap smaller than the params per-stock
# weight (t1-alpha-hedge-strategy, all 7 failing runs: weights clipped 0.2 -> 0.1 against the sizing sentence).
ANNUAL_NAME = re.compile(r"annual|(?:^|_)ann(?:$|_)|_yr$|_pa$", re.I)
CAP_PARAM = re.compile(r"^max_(?:position|weight|pos)\w*|\w*(?:position|weight)_cap\w*$|^cap_\w*weight\w*", re.I)


def _arch_unscaled(name: str, tree, assigned: dict) -> list[str]:
    import ast

    for n in ast.walk(tree):
        if not (isinstance(n, ast.Call) and n.args and (getattr(n.func, "id", None) == "arch_model"
                                                        or getattr(n.func, "attr", None) == "arch_model")):
            continue
        if any(k.arg == "rescale" and isinstance(k.value, ast.Constant) and k.value.value is True for k in n.keywords):
            continue
        seen, front, texts = set(), [n.args[0]], []
        for _ in range(5):
            nxt = []
            for e in front:
                texts.append(ast.unparse(e))
                for x in ast.walk(e):
                    if isinstance(x, ast.Name) and x.id not in seen:
                        seen.add(x.id)
                        nxt += assigned.get(x.id, [])
            front = nxt
        if re.search(r"\b100(?:\.0*)?\b|1e2|scale|pct|percent", " ".join(texts), re.I):
            continue
        return [f"{name} line {n.lineno}: arch_model({ast.unparse(n.args[0])}) fits raw decimal returns (arch warns "
                "'poorly scaled'; the optimizer barely leaves its start values) - fit on 100 * returns and convert "
                "back (omega / 1e4, sigma / 100)"]
    return []


def _annual_without_factor(name: str, tree) -> list[str]:
    import ast

    for n in ast.walk(tree):
        if (isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name)
                and ANNUAL_NAME.search(n.targets[0].id)):
            text = ast.unparse(n.value)
            if re.search(r"\.std\(|np\.std\(|\.var\(|np\.var\(", text) and not re.search(
                    r"sqrt|\*\*\s*0\.5|252|365|\b12\b|\b52\b|ann|period|freq|trading_days|days_per|scale|factor", text,
                    re.I):
                return [f"{name} line {n.lineno}: {n.targets[0].id} = {text} - named annualized but has no "
                        "annualization factor (x sqrt(periods)); annualize it, then apply any later rescaling"]
    return []


def _cap_clash(name: str, src: str) -> list[str]:
    try:
        params = params_json(_TASK_DIR) if _TASK_DIR is not None else {}
    except Exception:
        params = {}
    nums = {k: v for k, v in (params or {}).items() if _is_number(v)}
    caps = {k: v for k, v in nums.items() if CAP_PARAM.match(str(k))}
    weights = {k: v for k, v in nums.items() if "weight" in str(k).lower()
               and not re.search(r"max|min|cap|limit", str(k), re.I)}
    for ck, cv in caps.items():
        for wk, wv in weights.items():
            if abs(wv) > cv > 0 and re.search(r"['\"]" + re.escape(str(ck)) + r"['\"]", src):
                return [f"{name}: params {wk} = {wv} exceeds {ck} = {cv}; the task's sizing sentence decides - if it "
                        f"says to use {wk}, do not clip or rescale to {ck} (print the weights both ways)"]
    return []


def more_script_problems(scripts) -> list[str]:
    import ast

    found = []
    for path in scripts:
        try:
            src = pathlib.Path(path).read_text(encoding="utf-8", errors="replace")
            tree = ast.parse(src)
        except (OSError, SyntaxError, ValueError):
            continue
        name = pathlib.Path(path).name
        try:
            found += _arch_unscaled(name, tree, _assigns(tree)) + _annual_without_factor(name, tree) \
                + _cap_clash(name, src) + lint_panel_lag(name, tree) + lint_shadow(name, tree) \
                + lint_ewma_mean(name, tree) + lstsq_resid_squared(name, src) \
                + lint_return_mean_in_loss_var(name, tree, src)  # 6_9: last five
        except Exception as exc:
            log(f"script lint failed: {type(exc).__name__}: {exc}")
        if found:
            break
    return found

# 6_6: a CSV column of rates, prices or vols that is exactly 0 in every row (t1-yield-curve-bootstrap-immunization,
# r65_v6_5_r1: forward_rate saved as 0 in all rows, a default never filled), and an implied-vol column with one value in
# every row while the grid varies (t1-stochvol-implied-surface-new, ranout64_v6_4_r1: IV 0.282843 everywhere, the
# solver's fallback). Both hold final_answer once.
FILLED_COLUMN = re.compile(r"rate|yield|forward|price|vol|value|prob|spread|return|premium|delta|gamma|vega", re.I)
NOT_FILLED_COLUMN = re.compile(r"count|flag|n_|rank|index|id$|error|diff|change|pnl|breach|exceed|missing|is_|"
                               r"lag|signal|position|trade|cost|fee|tax|default|hit|knock|barrier|digital|payoff", re.I)
ALL_ZERO_MSG = ("{file}: {col} is exactly 0 in all {n} rows — a placeholder never filled? compute it for every row "
                "(or, if 0 is the true value everywhere, say so in a printed check)")
IV_COLUMN = re.compile(r"(?:^|_)(?:iv|implied_vol\w*|impl_vol\w*|black_vol|bs_vol)(?:$|_)", re.I)
CONSTANT_IV_MSG = ("{file}: {col} is {value} in all {n} rows while the grid varies — a fallback value where the "
                   "implied-vol solve failed? solve each point (bracket the root; report NaN only where no root exists)")


def filled_column_problems(frames: dict) -> list[str]:
    import pandas as pd

    found = []
    for fname, frame in frames.items():
        for col in frame.columns:
            name = str(col)
            values = pd.to_numeric(frame[col], errors="coerce")
            usable = values.dropna()
            if len(usable) < 5 or len(usable) < 0.8 * len(frame):
                continue
            if FILLED_COLUMN.search(name) and not NOT_FILLED_COLUMN.search(name) and (usable == 0).all():
                found.append(ALL_ZERO_MSG.format(file=fname, col=col, n=len(usable)))
                break
            if IV_COLUMN.search(name) and usable.nunique() == 1 and usable.iloc[0] != 0:
                others = [c for c in frame.columns if c != col
                          and pd.to_numeric(frame[c], errors="coerce").dropna().nunique() > 1]
                if others:
                    found.append(CONSTANT_IV_MSG.format(file=fname, col=col, value=f"{usable.iloc[0]:.6g}",
                                                        n=len(usable)))
                    break
    return found

# 6_7: a count outside the range the task states (t1-dupire-local-vol, r66_v6_6_r1: "Select 4-6 liquid expiries",
# n_expiries saved as 32). "select/choose/use/pick A-B <things>" (or "between A and B <things>") and a saved integer
# key n_/num_/number_of_ + the things (singular or plural) outside [A, B] is flagged.
COUNT_RANGE = re.compile(r"\b(?:select|choose|use|pick|keep|take)\s+(?:between\s+)?(\d+)\s*(?:[-–]|to|and)\s*(\d+)"
                         r"\s+((?:[a-z\-]+\s+){0,2}[a-z]+)", re.I)
COUNT_RANGE_MSG = ("{file}: {key} = {value}, but the task says to select {lo}-{hi} {what} — select within the stated "
                   "range (the task's own liquidity or quality criteria)")


def count_range_problems(jsons: dict, instruction: str) -> list[str]:
    ranges = []
    for m in COUNT_RANGE.finditer(instruction):
        lo, hi = int(m.group(1)), int(m.group(2))
        for word in m.group(3).lower().split():  # "liquid expiries": each word may be the counted thing
            word = re.sub(r"(?:ies)$", "ie", word).rstrip("s") if len(word) > 3 else word
            if lo <= hi and len(word) > 2:
                ranges.append((lo, hi, word))
    if not ranges:
        return []
    found = []
    for fname, data in jsons.items():
        for path, name, value in _leaves(data):
            if not (isinstance(value, int) and not isinstance(value, bool)):
                continue
            low = name.lower()
            for lo, hi, word in ranges:
                if re.fullmatch(rf"(?:n|num|number_of|count)_{word}s?", low) and not lo <= value <= hi:
                    found.append(COUNT_RANGE_MSG.format(file=fname, key=path, value=value, lo=lo, hi=hi,
                                                        what=word + "s"))
                    return found
    return found

# 6_9: from the diagnosis of r68_v6_8_r1 (5 units that pass in some runs): script lints (lag on a stacked frame
# without groupby, own kupiec/christoffersen shadowing the tested helpers, EWMA VaR with a non-zero mean) and output
# checks (Sharpe > 10, leverage as a signed sum, one column name at >3x different scale across files, grid float
# drift - a note only). 0 of 372 passing outputs flagged by each.
import numpy as np  # 6_9: used by the checks below

LAG_CALLS = {"shift", "diff", "pct_change"}


def _long_frames(tree):
    longs = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and isinstance(n.func.value, ast.Name):
            v, a = n.func.value.id, n.func.attr
            if a in ("pivot", "pivot_table", "groupby"):
                longs.add(v)
            if a == "sort_values":
                arg = n.args[0] if n.args else next((k.value for k in n.keywords if k.arg == "by"), None)
                if isinstance(arg, ast.List) and len(arg.elts) >= 2:
                    longs.add(v)
    return longs


def lint_panel_lag(name, tree):
    longs = _long_frames(tree)
    out = []
    for n in ast.walk(tree):
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr in LAG_CALLS:
            recv = n.func.value
            # np.log(X['c']).diff() -> unwrap one call
            if isinstance(recv, ast.Call) and recv.args:
                recv = recv.args[0]
            if isinstance(recv, ast.Subscript) and isinstance(recv.value, ast.Name) and recv.value.id in longs:
                if "groupby" not in ast.unparse(n):
                    out.append(f"{name} line {n.lineno}: {ast.unparse(n)[:60]} lags a stacked (multi-entity) frame without groupby - "
                                    "lag within each entity: X.groupby(id)[col].shift(1), or pivot first")
    return out


BACKTEST = {"kupiec_pof", "christoffersen"}
# 2. own function shadowing a tested helper name, without importing it
def lint_shadow(name, tree):
    imported = {a.asname or a.name for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)
                and (n.module or "").startswith("helpers") for a in n.names}
    defs = {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
    # 6_11: also an own christoffersen_ind_lr / kupiec_lr (r71 evt-pot-var: its LR_ind used the nominal rate as the null)
    hit = sorted(d for d in defs - imported if d in BACKTEST or re.search(r"christoffersen|kupiec", d, re.I))
    return [f"{name}: own {hit} - use the tested helpers.risk functions of that name; keep yours only as a cross-check"] if hit else []


# 3. EWMA sigma with a non-zero mean in normal_var_es (reaching definitions within the enclosing block chain)
def _stmt_blocks(tree):
    """map node -> list of (stmt-list id) ancestors"""
    chain = {}
    def visit(node, anc):
        for field, val in ast.iter_fields(node):
            if isinstance(val, list):
                sub = anc + [id(val)]
                for x in val:
                    if isinstance(x, ast.AST):
                        chain[x] = sub
                        visit(x, sub)
            elif isinstance(val, ast.AST):
                chain[val] = anc
                visit(val, anc)
    visit(tree, [])
    return chain


def lint_ewma_mean(name, tree):
    chain = _stmt_blocks(tree)
    assigns = []
    for n in ast.walk(tree):
        if isinstance(n, ast.Assign):
            for t in n.targets:
                for x in ast.walk(t):
                    if isinstance(x, ast.Name):
                        assigns.append((x.id, n))

    def reach(var, at):
        anc = chain.get(at, [])
        best = None
        for v, a in assigns:
            if v == var and a.lineno < at.lineno:
                ach = chain.get(a, [])
                if ach == anc[:len(ach)] and (best is None or a.lineno > best.lineno):
                    best = a
        return best

    def closure_text(node, depth=6):
        texts, todo, seen = [], [node], set()
        while todo and depth:
            nxt = []
            for nd in todo:
                texts.append(ast.unparse(nd))
                for x in ast.walk(nd):
                    if isinstance(x, ast.Name) and (x.id, id(nd)) not in seen:
                        seen.add((x.id, id(nd)))
                        a = reach(x.id, nd if hasattr(nd, "lineno") else node)
                        if a is not None:
                            nxt.append(a)
            todo, depth = [t.value if isinstance(t, ast.Assign) else t for t in nxt], depth - 1
            todo = nxt
        return chr(10).join(texts)

    out = []
    for n in ast.walk(tree):
        if isinstance(n, ast.Call) and ast.unparse(n.func).endswith("normal_var_es") and len(n.args) >= 2:
            mu, sig = n.args[0], n.args[1]
            a = reach(sig.id, n) if isinstance(sig, ast.Name) else sig
            if a is not None and re.search(r"ewma", closure_text(a), re.I) and not (isinstance(mu, ast.Constant) and mu.value == 0):
                out.append(f"{name} line {n.lineno}: normal_var_es({ast.unparse(mu)}, EWMA sigma) - EWMA/RiskMetrics VaR uses mean 0 "
                            "unless the task gives one")
    return out




def _c_leaves(v, where=""):
    if isinstance(v, dict):
        if set(v) == {"value"}:
            yield where, v["value"]
            return
        for k, x in v.items():
            yield from _c_leaves(x, k)
    elif isinstance(v, (int, float)) and not isinstance(v, bool):
        yield where, v


def sharpe_size_problems(jsons):
    return [f"{f}: {k}={v:.3g} — an annualised Sharpe over 10 is implausible: compute it per path or pooled, never on a cross-path average"
            for f, d in jsons.items() for k, v in _c_leaves(d) if "sharpe" in k.lower() and isinstance(v, (int, float))
            and abs(v) > 10]


def leverage_gross_problems(jsons):
    out = []
    for f, d in jsons.items():
        flat = dict(_c_leaves(d))
        fam = {}
        for k, v in flat.items():
            m = re.fullmatch(r"(.*?)_?(\d+)", k)
            if m and isinstance(v, (int, float)):
                fam.setdefault(m.group(1), []).append(v)
        for k, v in flat.items():
            if "leverage" not in k.lower() or not isinstance(v, (int, float)):
                continue
            for p, vals in fam.items():
                if len(vals) >= 2 and min(vals) < 0 < max(vals) and math.isclose(v, sum(vals), rel_tol=1e-6, abs_tol=1e-12) \
                        and not math.isclose(v, sum(map(abs, vals)), rel_tol=1e-6):
                    out.append(f"{f}: {k} = signed sum of {p}_i (mixed signs); leverage is gross: sum |w|")
    return out


# 5. float drift in grid columns; same-named column across CSVs at different scale
def grid_drift_notes(frames):
    import pandas as pd

    out = []
    for f, fr in frames.items():
        for c in fr.columns:
            s = pd.to_numeric(fr[c], errors="coerce").dropna()
            if s.empty:
                continue
            v = s.to_numpy(float)
            v = v[np.isfinite(v)]
            if v.size < 3:
                continue
            r = np.round(v, 2)
            tol = 1e-12 * np.maximum(1.0, np.abs(v))
            drift = (v != r) & (np.abs(v - r) < tol) & (r != 0)
            onstep = np.abs(v - r) < tol
            if len(np.unique(r)) < 3:
                continue
            outward = (v.max() > r.max() and drift[v.argmax()]) or (v.min() < r.min() and drift[v.argmin()])
            if outward and onstep.all():
                out.append(f"{f}: {c} has float-drift values like {v[drift][0]!r} among round ones — round the grid (np.round(np.linspace(a, b, n), 10))")
    return out


def cross_scale_problems(frames):
    import pandas as pd

    out = []
    cols = {}
    for f, fr in frames.items():
        for c in fr.columns:
            s = pd.to_numeric(fr[c], errors="coerce").dropna()
            if len(s) >= 5 and (s > 0).all():
                cols.setdefault(c, []).append((f, float(s.median())))
    for c, lst in cols.items():
        if len(lst) >= 2 and re.search(r"vol|rate|yield|price|prob", c, re.I):
            meds = [m for _, m in lst]
            if max(meds) / min(meds) > 3:
                out.append(f"{lst[0][0]}: column {c} has medians {[round(m, 6) for _, m in lst]} across {[f for f, _ in lst]} - "
                            "the same name in different units across files (sqrt(total variance) vs vol, % vs decimal)?")
    return out

# 6_9: from the diagnosis of r68_v6_8_r1 (group B): lstsq's 2nd return squared again (fama-french VIF), an
# average with an absorbing row added (credit), stated fixed decimals not kept (binance), a Monte Carlo SE of 0
# next to an estimate (localvol), a total that differs from its count table (credit), a call price curve against
# a stated shape (localvol). 0 of 374 passing outputs and 0 of 39 verified solutions flagged.
def lstsq_resid_squared(name, src):
    import ast

    try:
        tree = ast.parse(src)
    except SyntaxError:
        return []
    scopes = [tree] + [n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
    found = []
    for scope in scopes:
        body_nodes = []
        stack = list(ast.iter_child_nodes(scope))
        while stack:  # this scope only (nested functions are their own scope)
            n = stack.pop()
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)):
                continue
            body_nodes.append(n)
            stack.extend(ast.iter_child_nodes(n))
        assigns = {}  # name -> [(line, from_lstsq)]
        for n in body_nodes:
            if isinstance(n, (ast.Assign, ast.AugAssign, ast.AnnAssign)):
                targets = n.targets if isinstance(n, ast.Assign) else [n.target]
                lstsq = (isinstance(n, ast.Assign) and isinstance(n.value, ast.Call)
                         and isinstance(n.value.func, ast.Attribute) and n.value.func.attr == "lstsq")
                for t in targets:
                    elts = t.elts if isinstance(t, ast.Tuple) else [t]
                    for i, e in enumerate(elts):
                        if isinstance(e, ast.Name):
                            assigns.setdefault(e.id, []).append((n.lineno, lstsq and isinstance(t, ast.Tuple) and i == 1))
            elif isinstance(n, ast.For):
                for e in (n.target.elts if isinstance(n.target, ast.Tuple) else [n.target]):
                    if isinstance(e, ast.Name):
                        assigns.setdefault(e.id, []).append((n.lineno, False))
        for n in body_nodes:
            if isinstance(n, ast.BinOp) and isinstance(n.op, ast.Pow) and isinstance(n.left, ast.Name):
                prior = [a for a in assigns.get(n.left.id, []) if a[0] < n.lineno]
                if prior and max(prior)[1]:
                    found.append(f"{name} line {n.lineno}: {ast.unparse(n)} squares the 2nd return of "
                                 "np.linalg.lstsq, which is already the SUM of squared residuals (an R^2 from it "
                                 "is wrong); use y - X @ beta for residuals")
    return found[:1]

# ---- C2 output: an avg/mean JSON scalar equal to the mean of a saved CSV column with one extra row of 1 (or 0)
#      appended (an absorbing / default row averaged in), and not equal to the column mean itself.
def _c2_frames(out):
    import pandas as pd
    frames = {}
    for p in out.glob("*.csv"):
        try:
            frames[p.name] = pd.read_csv(p)
        except Exception:
            pass
    return frames

def _c2_leaves(v, where=""):
    if isinstance(v, dict):
        for k, x in v.items():
            yield from _c2_leaves(x, f"{where}.{k}" if where else str(k))
    elif isinstance(v, (int, float)) and not isinstance(v, bool):
        yield where, float(v)

def extra_row_average(out):
    import json

    import pandas as pd
    frames = _c2_frames(out)
    found = []
    for jp in out.glob("*.json"):
        try:
            data = json.loads(jp.read_text())
        except Exception:
            continue
        for where, v in _c2_leaves(data):
            if not re.search(r"(?:^|[._])(?:avg|mean|average)(?:_|$)", where.split(".")[-1], re.I):
                continue
            for cname, f in frames.items():
                for col in f.columns:
                    x = pd.to_numeric(f[col], errors="coerce")
                    if x.isna().any() or len(x) < 3:
                        continue
                    n, s = len(x), float(x.sum())
                    tol = 1e-6 * max(1, abs(v))
                    if abs(s / n - v) <= tol:
                        break  # matches this column's own mean
                    for extra in (1.0, 0.0):
                        if abs((s + extra) / (n + 1) - v) <= tol and abs(s / n - v) > 1e-4:
                            found.append(f"{jp.name}: {where} = {v:.6g} is the mean of {cname}:{col} with one extra "
                                         f"value {extra:g} ({n + 1} rows); the saved table has {n} rows (mean "
                                         f"{s / n:.6g}) — an absorbing/default row averaged in?")
    return found[:1]

# ---- C3 output: the task says CSV floats use fixed N decimals: flag float-looking cells with other decimals,
#      and whole-number id/time columns saved as "123.0" (an int column with blanks turned float by pandas).
FIXED_DECIMALS = re.compile(r"(?:(?:every|all|each)\s+(?:float|numeric)[^.\n]{0,60}?(?:fixed(?:-point)?(?:\s+with)?|exactly)\s+(\w+)\s+decimal"
                   r"|(?:fixed|exactly)\s+(\w+)\s+decimal(?:\s+places?)?\s+(?:for\s+)?(?:every|all|each)\s+(?:float|numeric))", re.I)
NUMBER_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8}

def fixed_decimals(out, instruction):
    import csv

    m = FIXED_DECIMALS.search(instruction)
    found = []
    if m:
        w = m.group(1) or m.group(2)
        d = NUMBER_WORDS.get(w.lower()) or (int(w) if w.isdigit() else None)
        if d:
            for p in out.glob("*.csv"):
                with open(p, newline="") as fh:
                    rows = list(csv.DictReader(fh))
                bad = {}
                for r in rows:
                    for k, v in r.items():
                        if v and re.fullmatch(r"-?\d+\.\d+", v or "") and len(v.split(".")[1]) != d:
                            bad.setdefault(k, v)
                if bad:
                    found.append(f"{p.name}: the task asks for {d} decimals in every float field; "
                                 + ", ".join(f"{k}={v!r}" for k, v in list(bad.items())[:4])
                                 + f" (format with f'{{x:.{d}f}}' per cell; blank stays blank)")
    # whole-number columns with blanks written as x.0
    for p in out.glob("*.csv"):
        try:
            with open(p, newline="") as fh:
                rows = list(csv.DictReader(fh))
        except Exception:
            continue
        for k in (rows[0].keys() if rows else []):
            vals = [r[k] for r in rows if r[k] not in ("", None)]
            blanks = sum(1 for r in rows if r[k] in ("", None))
            if blanks and vals and all(re.fullmatch(r"-?\d+\.0", v) for v in vals) \
                    and re.search(r"(?:^|_)(?:id|ms|time|count|index|n)(?:_|$)", k, re.I):
                found.append(f"{p.name}: column {k} holds whole numbers written as {vals[0]!r} next to blank cells "
                             "(pandas turned the int column float); write them as integers (Int64 or str(int(x)))")
                break
    return found[:2]

# ---- C4 output: a Monte Carlo standard error of exactly 0 next to a non-zero estimate (placeholder/copied value).
def zero_mc_se(out, instruction):
    import json

    if not re.search(r"monte\s*carlo|\bMC\b|simulat", instruction, re.I):
        return []
    found = []
    for jp in out.glob("*.json"):
        try:
            data = json.loads(jp.read_text())
        except Exception:
            continue
        flat = dict(_c2_leaves(data))
        for k, v in flat.items():
            m = re.fullmatch(r"(.*?)(?:_se|_stderr|_std_err|_standard_error)", k)
            twins = [j for j in flat if m and j != k and j.startswith(m.group(1)) and abs(flat[j]) > 0
                     and not re.search(r"_se$|_stderr$|std_err|standard_error", j)] if m else []
            if m and v == 0 and twins:
                found.append(f"{jp.name}: {k} = 0 next to {twins[0]} = {flat[twins[0]]:.6g}: a Monte Carlo "
                             "estimate has a non-zero standard error; the value looks copied or a placeholder")
    return found[:1]



COUNT_TIME = re.compile(r"year|date|time|month|period|quarter",re.I)
def total_vs_count_table(out):
    import json

    import pandas as pd

    tabs={}
    for p in out.glob("*.csv"):
        try: f=pd.read_csv(p)
        except Exception: continue
        num=[c for c in f.columns if pd.api.types.is_numeric_dtype(f[c]) and not COUNT_TIME.search(str(c))]
        if not num or len(f)<2: continue
        vals=f[num].to_numpy(dtype=float)
        if pd.isna(vals).any() or not (vals==vals.round()).all() or (vals<0).any(): continue
        tabs[p.name]=float(vals.sum())
    found=[]
    for jp in out.glob("*.json"):
        try: d=json.loads(jp.read_text())
        except Exception: continue
        for where,v in _c2_leaves(d):
            if not re.fullmatch(r"total_\w+",where.split(".")[-1]) or v!=round(v) or v<10: continue
            near=[(n,g) for n,g in tabs.items() if g!=v and abs(g-v)<=0.1*v]
            exact=[n for n,g in tabs.items() if g==v]
            if len(near)==1 and not exact:
                found.append(f"{jp.name}: {where} = {v:.0f} but the counts in {near[0][0]} sum to {near[0][1]:.0f} - a total "
                              "counts the same rows its table shows")
    return found


CURVE_SHAPE_RULE = re.compile(r"convex\s+in\s+(?:the\s+)?strike|non-?increasing\s+in\s+(?:the\s+)?strike",re.I)
def curve_shape_problems(out, instruction):
    import numpy as np
    import pandas as pd

    if not CURVE_SHAPE_RULE.search(instruction): return []
    want_convex=bool(re.search(r"convex\s+in\s+(?:the\s+)?strike",instruction,re.I))
    found=[]
    for p in out.glob("*.csv"):
        try: f=pd.read_csv(p)
        except Exception: continue
        kcol=next((c for c in f.columns if str(c).lower() in ("strike","k","strike_usd")),None)
        pcols=[c for c in f.columns if re.search(r"call.*(price|value)|^call$|^c$",str(c),re.I) and pd.api.types.is_numeric_dtype(f[c])]
        if kcol is None or not pcols: continue
        gcol=next((c for c in f.columns if re.search(r"expiry|maturity|tenor|^t$",str(c),re.I) and c!=kcol),None)
        groups=f.groupby(gcol) if gcol else [(None,f)]
        for g,sub in groups:
            sub=sub.sort_values(kcol); K=sub[kcol].to_numpy(float)
            for pc in pcols[:1]:
                C=sub[pc].to_numpy(float)
                if len(K)<3 or np.isnan(C).any() or (np.diff(K)<=0).any(): continue
                s=np.diff(C)/np.diff(K)
                if (s>1e-8).any():
                    found.append(f"{p.name}: {pc} rises with strike for {gcol} {g} (slope {s.max():.3g}); the task states non-increasing in strike")
                elif want_convex and (np.diff(s)< -1e-8).any():
                    i=int(np.argmin(np.diff(s)))
                    found.append(f"{p.name}: {pc} is not convex in strike for {gcol} {g} near K={K[i+1]:g} (slope change {np.diff(s)[i]:.3g} on the saved grid); repair on the saved strikes (lower convex envelope) and re-check with slope differences, not np.gradient")
                if found: break
            if found: break
    return found[:1]

# 7_11c: a rank column in a ranked table (per date/scenario group) with blank ranks next to ranked rows (a NaN score
# upstream, e.g. a null sign, left rows unranked) or with repeated ranks (rank(method='min') on tied scores) while the
# task never says tied rows share a rank.
RANK_COL = re.compile(r"(?:^|_)rank(?:$|_)", re.I)
RANK_GROUP = re.compile(r"date|scenario|period|month|asof|quarter", re.I)
RANK_SUMMARY = re.compile(r"(?:best|worst|min|max|mean|avg|average|median|prior|prev|previous|last|initial|change|"
                          r"spread|diff|delta|pct|percentile)_?rank|rank_?(?:change|spread|diff|delta|pct|percentile|"
                          r"corr|ic)", re.I)
RANK_TIES_OK = re.compile(r"ties?\s+(?:share|get|receive|keep)|same\s+rank|dense|average\s+rank|method\s*=|"
                          r"min(?:imum)?\s+rank|tied\s+\w+\s+(?:share|get)|share\s+(?:a|the)\s+rank", re.I)
def rank_cover_problems(frames, instruction):
    import pandas as pd

    found = []
    for name, f in frames.items():
        rcols = [c for c in f.columns if RANK_COL.search(str(c)) and not RANK_SUMMARY.search(str(c))]
        if not rcols or len(f) < 3:
            continue
        gcol = next((c for c in f.columns if RANK_GROUP.search(str(c)) and c not in rcols
                     and f[c].duplicated().any()), None)
        for c in rcols:
            col = pd.to_numeric(f[c], errors="coerce")
            if col.notna().sum() < 2 or (col.dropna() != col.dropna().round()).any() or col.min() < 1:
                continue
            groups = col.groupby(f[gcol], sort=False) if gcol is not None else [(None, col)]
            where = (lambda g: f" for {gcol} {g}") if gcol is not None else (lambda g: "")
            for g, r in groups:
                blank, vals = int(r.isna().sum()), r.dropna()
                if blank and (len(vals) or col.notna().any()):
                    found.append(f"{name}: {c} is blank on {blank} of {len(r)} rows{where(g)}; every row of a ranked "
                                 "table gets a rank 1..N (a NaN score upstream, e.g. a null sign or signal, leaves "
                                 "rows unranked: map it to the task's neutral value, often 0)")
                    break
                if vals.duplicated().any() and not RANK_TIES_OK.search(instruction):
                    found.append(f"{name}: {c} repeats rank {int(vals[vals.duplicated()].iloc[0])}{where(g)} (tied "
                                 "rows share a rank); the task does not say ties share a rank, so number them 1..N "
                                 "with the task's tie-breaker (sort, then rank by position)")
                    break
    return found[:2]

# 7_11c: a CSV column saved as formatted text ('0.02%', '$655.24', '24,799,876') from a source workbook while the task
# asks for numbers (decimal ratios, numeric dollars): a reader's float() fails or the units are off by 100.
FORMATTED_NUM = re.compile(r"\s*\(?-?\$?\s?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?\)?\s*(?:%|[KMB]\b)?\s*")
def formatted_text_problems(out, instruction):
    import pandas as pd

    if not re.search(r"\bdecimal|\bnumeric|\bas numbers?\b|\bfloat", instruction, re.I):
        return []
    found = []
    for p in sorted(out.glob("*.csv")):
        try:
            f = pd.read_csv(p, dtype=str, keep_default_na=False)
        except Exception:
            continue
        for c in f.columns:
            vals = [v for v in f[c] if v.strip()]
            if len(vals) < 2 or not all(FORMATTED_NUM.fullmatch(v) for v in vals):
                continue
            marked = [v for v in vals if re.search(r"[%$]|\d,\d{3}", v)]
            if marked and len(marked) >= len(vals) / 2:
                found.append(f"{p.name}: column {c} holds formatted text such as {marked[0]!r}; the task asks for "
                             "numbers: parse it (drop $ and thousands commas, '%' / 100 for a decimal ratio) and save "
                             "plain floats")
                break
    return found[:2]

NUMBER_TEXT = re.compile(r"-?\d+\.\d+(?:[eE][-+]?\d+)?")
TEXT_KEY = re.compile(r"version|(?:^|_)(?:id|ids|code|cik|cusip|isin|ticker|date|time|tenor|label|name)(?:$|_)", re.I)
NUMBER_TEXT_MSG = ("{fname}: {path} = {value!r} and {more} other number(s) are saved as JSON strings; save JSON "
                   "numbers (round(x, 8) keeps the decimals; never f'{{x:.8f}}'), or a reader cannot do arithmetic on them")


def json_number_string_problems(jsons: dict) -> list[str]:
    """7_12 (r76 event-study: caar_by_day saved as '-0.00263260' strings, so every test that added them failed):
    string leaves that are plain decimal numbers, two or more in one file, under keys that are not naturally text."""
    found = []
    for fname, data in jsons.items():
        hits = []

        def walk(node, path):
            if isinstance(node, dict):
                for k, v in node.items():
                    if not TEXT_KEY.search(str(k)):
                        walk(v, f"{path}.{k}" if path else str(k))
            elif isinstance(node, list):
                for i, v in enumerate(node):
                    walk(v, f"{path}[{i}]")
            elif isinstance(node, str) and NUMBER_TEXT.fullmatch(node.strip()):
                hits.append((path, node))

        walk(data, "")
        if len(hits) >= 2:
            found.append(NUMBER_TEXT_MSG.format(fname=fname, path=hits[0][0], value=hits[0][1], more=len(hits) - 1))
    return found[:2]


def spec_problems(out: pathlib.Path, instruction: str, inputs: frozenset[str] = frozenset(),
                  task_dir: pathlib.Path | None = None) -> list[str]:
    """The spec audit of the saved files (see the comment above); at most SPEC_PER_FILE findings per file."""
    import json

    import pandas as pd

    jsons, frames = {}, {}
    for path in sorted(out.rglob("*")):
        if not path.is_file() or path.is_symlink() or path.name in SCORER_FILES:
            continue
        try:
            if path.suffix == ".json":
                jsons[path.name] = json.loads(path.read_text(encoding="utf-8"))
            elif path.suffix == ".csv" and path.stat().st_size < 20_000_000:
                frames[path.name] = pd.read_csv(path)
        except Exception:
            continue  # output_problems reports files that do not open
    found = header_problems(out, instruction, inputs)
    templates = key_templates(instruction)
    for fname, data in jsons.items():
        found += template_problems(fname, data, instruction, templates)
    found += clamp_problems(jsons, frames, instruction)
    found += json_number_string_problems(jsons)  # 7_12
    found += placeholder_problems(jsons, frames)
    task_dir = task_dir if task_dir is not None else _TASK_DIR
    for check in (lambda: date_bound_problems(frames, instruction, task_dir),  # 5_2
                  lambda: p_value_problems(jsons, frames, instruction),
                  lambda: sum_problems(jsons, frames, instruction),
                  lambda: total_problems(jsons, frames),
                  lambda: bool_text_problems(out, frames, instruction),  # 5_6
                  lambda: var_es_problems(jsons, frames, instruction),  # 5_9
                  lambda: hedge_pnl_problems(jsons, instruction),  # 5_10
                  lambda: alpha_beta_problems(jsons, frames),  # 5_10
                  lambda: vol_scale_problems(jsons, frames),  # 5_12
                  lambda: notional_scale_problems(jsons, frames, instruction),
                  lambda: method_agreement_problems(jsons),
                  lambda: count_name_problems(jsons, task_dir),
                  lambda: ledger_problems(frames),
                  lambda: hit_rate_problems(jsons),
                  lambda: month_date_problems(jsons, instruction),
                  lambda: brace_key_problems(jsons, instruction),
                  lambda: zero_record_problems(jsons),
                  lambda: kappa_problems(jsons),  # 6_1
                  lambda: zero_file_problems(jsons),
                  lambda: sqrt_scale_problems(frames, instruction),
                  lambda: window_count_problems(jsons, task_dir),
                  lambda: omega_unit_problems(jsons),
                  lambda: listed_key_problems(jsons, instruction),
                  lambda: zero_price_problems(frames),  # 6_2
                  lambda: input_key_problems(frames, task_dir),  # 6_3
                  lambda: garch_start_problems(jsons),
                  lambda: object_key_problems(jsons, instruction),  # 6_5
                  lambda: generator_problems(out),
                  lambda: checkpoint_problems(out),
                  lambda: filled_column_problems(frames),  # 6_6
                  lambda: count_range_problems(jsons, instruction),  # 6_7
                  lambda: sharpe_size_problems(jsons),  # 6_9
                  lambda: leverage_gross_problems(jsons),
                  lambda: cross_scale_problems(frames),
                  lambda: extra_row_average(out),  # 6_9 group B
                  lambda: fixed_decimals(out, instruction),
                  lambda: rank_cover_problems(frames, instruction),  # 7_11c
                  lambda: formatted_text_problems(out, instruction),
                  lambda: zero_mc_se(out, instruction),
                  lambda: total_vs_count_table(out),
                  lambda: curve_shape_problems(out, instruction),
                  lambda: exact_key_problems(jsons, instruction),  # 6_11
                  lambda: variant_key_problems(jsons, instruction)):
        try:  # one check failing never hides the others
            found += check()
        except Exception as exc:
            log(f"spec audit check failed: {type(exc).__name__}: {exc}")
    per_file: dict[str, int] = {}
    kept = []
    for problem in found:
        fname = problem.split(":", 1)[0].split(".", 1)[0]
        per_file[fname] = per_file.get(fname, 0) + 1
        if per_file[fname] <= SPEC_PER_FILE:
            kept.append(problem)
    return kept


HOLD_MARKS = ("are not saved yet", "does not open", "the task drops the '0.'", "the task asks for an integer percent",
              "header differs from the task's", "header lacks the task's", "keys of the form",
              "where the task's example has a number",
              "check: summary value differs from", "but the task clamps",
              "a date-only end bound includes the whole day", "a p-value outside [0, 1]", "but it holds p-values",
              "a test that ran gives a number in [0, 1]", "a p-value its siblings have",
              "but the task states they sum to 1", "the fit did not converge",
              "booleans are written True/False; the task shows true/false", "VaR is a loss quantile", "ES (the mean loss beyond VaR) is above VaR", "check the coefficient order",
              "a delta hedge offsets most of the option's move", "save every key the example shows",
              "looks like a volatility in percent units", "report it in the same units as",
              "disagrees with the other methods for the same quantity", "the name counts prices",
              "one position at a time", "almost no day has a positive return", "a date written out in words",
              "save every key the task lists", "a default left in place",
              "a mean-reversion speed is positive", "numbers are exactly 0",
              "the task scales the 1-day",
              "not the estimation window", "different units (a fit on 100 * returns",
              "name them exactly as the task does", "a pricing branch that returned its default",
              "keep ids in the input's own form",
              "are the optimizer's start values",
              "key it by the task's own category labels", "z-scores with ddof=1 before PCA",
              "but a generator (rate) matrix has rows that sum to 0", "must report the same value as that row",
              "a placeholder never filled?", "a fallback value where the implied-vol solve failed?",
              "select within the stated range", "lags a stacked (multi-entity) frame without groupby",
              "use the tested helpers.risk functions", "EWMA/RiskMetrics VaR uses mean 0", "an annualised Sharpe over 10",
              "leverage is gross", "the same name in different units across files",
              "an absorbing/default row averaged in?", "decimals in every float field", "write them as integers",
              "has a non-zero standard error", "a total counts the same rows its table shows", "the task states non-increasing in strike",
              "not convex in strike for", "puts a RETURN mean into a loss-space VaR/ES",
              "the task asks for an MLE fit, but the script estimates",
              "as well — include it", "save exactly the keys the task lists", "save only the keys the task lists")
HOLD_MARKS = HOLD_MARKS + ("every row of a ranked table gets a rank 1..N", "number them 1..N with the task's tie-breaker",
                           "holds formatted text such as")  # 7_11c
HOLD_MARKS = HOLD_MARKS + ("are saved as JSON strings; save JSON numbers",)  # 7_12


# 5_9: findings about the files themselves, their headers and keys; every other finding is about values, and while
# named files are missing it carries AFTER_MISSING
AFTER_MISSING = " (fix after the missing files are saved)"
NOT_VALUE_MARKS = ("are not saved yet", "does not open", "is a symbolic link", "files saved; the limit",
                   "header differs from the task's", "header lacks the task's", "keys of the form",
                   "key(s) of the task's example missing", "(as in the task's example), not",
                   "the task drops the '0.'", "the task asks for an integer percent",
                   "booleans are written True/False")


def value_level(problem: str) -> bool:
    if problem.endswith(("is empty", "has a header but no rows")):
        return False
    return not any(m in problem for m in NOT_VALUE_MARKS)


def holds_finish(problem: str) -> bool:
    """Whether an output problem holds the first final_answer (once): a run that ends with it fails. Keys missing
    against the task's JSON example (4_1) stay a note only, as before: examples often show a subset of the keys."""
    return problem.endswith(("is empty", "has a header but no rows")) or any(m in problem for m in HOLD_MARKS)


# 5_4: a fit that stopped without converging (t1-ipca-latent-factors, v5_3 r1 and r2: both saved als_converged=false
# after 200 = max_iter iterations, testing the change in the parameters, which drift under the factor rotation, and
# finished with budget left). Only a saved key named *converged* that is false, or a key named like iterations/n_iter
# whose value equals a max-iterations parameter of the task's params JSON. Holds final_answer once.
CONVERGED_KEY = re.compile(r"converged", re.I)
NOT_CONVERGED_KEY = re.compile(r"not|non|unconverged|fail", re.I)  # "not_converged": false is good news
ITERATIONS_KEY = re.compile(r"(?:^|_)(?:n_?)?(?:iter|iters|iteration|iterations|its)(?:_used|_run|_taken|_done)?$|"
                            r"^n_?iter", re.I)
MAX_ITER_KEY = re.compile(r"max(?:imum)?_?(?:n_?)?(?:iter|iters|iteration|iterations|its)$|maxiter", re.I)
CONVERGE_MSG = ("{file}: {key} is {value} — the fit did not converge; check the stopping rule (test the change in the "
                "objective) before finishing")


def max_iterations(task_dir: pathlib.Path | None) -> dict[str, int]:
    """The max-iterations parameters (name -> value) in the task's params JSON, nested objects included."""
    if task_dir is None:
        return {}
    try:
        params = params_json(task_dir)
    except Exception:
        return {}
    found: dict[str, int] = {}

    def walk(value) -> None:
        if isinstance(value, dict):
            for key, inner in value.items():
                if isinstance(inner, (dict, list)):
                    walk(inner)
                elif (MAX_ITER_KEY.search(str(key)) and isinstance(inner, int) and not isinstance(inner, bool)
                      and inner > 1):
                    found[str(key)] = inner
        elif isinstance(value, list):
            for inner in value[:50]:
                walk(inner)

    walk(params)
    return found


def convergence_problems(fname: str, data, limits: dict[str, int]) -> list[str]:
    """A saved key named *converged* equal to false, or an iterations count equal to a max-iterations parameter."""
    found = []
    for path, name, value in _leaves(data):
        path = path[:-len(".value")] if path.endswith(".value") else path
        if CONVERGED_KEY.search(name) and not NOT_CONVERGED_KEY.search(name):
            if value is False or (isinstance(value, str) and value.strip().lower() == "false"):
                found.append(CONVERGE_MSG.format(file=fname, key=path, value="False"))
        elif (limits and ITERATIONS_KEY.search(name) and not MAX_ITER_KEY.search(name) and "max" not in name.lower()
              and isinstance(value, int) and not isinstance(value, bool) and value in limits.values()):
            limit = next(k for k, v in limits.items() if v == value)
            found.append(CONVERGE_MSG.format(file=fname, key=path, value=f"{value}, the {limit} limit"))
        if len(found) >= 2:
            break
    return found


def output_problems(out: pathlib.Path, instruction: str, inputs: frozenset[str] = frozenset(),
                    task_dir: pathlib.Path | None = None) -> list[str]:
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
    may_be_empty = empty_allowed(instruction, named)
    missing = [name for name in named if not (out / name).exists()]
    if missing:  # one line, so a task with many files shows all of them
        problems.append(f"{len(missing)} of {len(named)} files named in the task are not saved yet: "
                        f"{', '.join(missing)}")
    if len(files) > 256:
        problems.append(f"{len(files)} files saved; the limit is 256")
    iteration_limits = max_iterations(task_dir if task_dir is not None else _TASK_DIR)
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
                only = [n for n in named if n.lower().endswith(".json")] == [path.name]  # 5_11
                problems += json_structure(path.name, data, templates, only_json=only, prose=instruction) \
                    if templates else []
                try:  # 5_4: a solver flag that says the fit stopped without converging
                    problems += convergence_problems(path.name, data, iteration_limits)
                except Exception as exc:
                    log(f"convergence check failed: {type(exc).__name__}: {exc}")
            elif path.suffix == ".csv":
                import pandas as pd

                frame = pd.read_csv(path)
                if frame.empty and path.name not in may_be_empty:  # 5_1: unless the task allows a header only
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
    try:  # 5_1: the spec audit (headers, key templates, clamps, placeholders); a failure here never hides the rest
        problems += spec_problems(out, instruction, inputs, task_dir)
    except Exception as exc:
        log(f"spec audit failed: {type(exc).__name__}: {exc}")
    if missing:  # 5_9: the missing files first (credit migration 5_8 chased a NaN p-value with 5 files unsaved)
        problems = [p + AFTER_MISSING if value_level(p) else p for p in problems]
    problems.sort(key=lambda p: not holds_finish(p))  # the findings that hold final_answer first (stable)
    return problems[:8]


# 5_3: a parameter the task names but the final script never uses (learn_v5_2_r1, t1-barrier-garch-var: n_contracts
# was read into a variable that fed nothing saved). Report only: it never holds final_answer (no HOLD_MARKS phrase).
PARAMS_FILE = re.compile(r"param|config", re.I)
PARAMS_SKIP = {"description", "notes", "note", "seed", "random_seed", "version", "comment", "comments", "name", "id"}


def params_json(task_dir: pathlib.Path) -> dict:
    """The top-level keys of the task's parameter files (input JSON objects named *param* or *config*), merged."""
    import json

    merged: dict = {}
    for path in input_files(pathlib.Path(task_dir), record=False):
        if path.suffix.lower() != ".json" or not PARAMS_FILE.search(path.stem):
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if isinstance(data, dict):
            merged.update(data)
    return merged


def _named_in(instruction: str, key: str) -> bool:
    """Whether the task names the key as a parameter: in backticks or quotes always; as a bare word only when the key
    is long enough not to be an ordinary word or symbol (K, r, T) and is not on the skip list."""
    quoted = re.search(r"[`'\"]" + re.escape(key) + r"[`'\"]", instruction)
    if quoted:
        return True
    if key.lower() in PARAMS_SKIP or len(key) <= 3 or "_" not in key:
        return False
    return re.search(r"(?<![\w.])" + re.escape(key) + r"(?![\w])", instruction) is not None


def _target_names(target) -> list[str] | None:
    """Names bound by a plain assignment target (a name or a tuple of names), else None."""
    import ast

    if isinstance(target, ast.Name):
        return [target.id]
    if isinstance(target, ast.Starred):
        return _target_names(target.value)
    if isinstance(target, (ast.Tuple, ast.List)):
        names = []
        for elt in target.elts:
            sub = _target_names(elt)
            if sub is None:
                return None
            names += sub
        return names
    return None


def _live_keys(script_text: str, keys: list[str]) -> set[str] | None:
    """Keys whose value reaches something the script does (a call, a saved dict, a return, a condition): a key read
    into variables that feed only other unused variables is not live. None when the script does not parse."""
    import ast

    import warnings

    try:
        with warnings.catch_warnings():  # invalid escapes in the model's strings warn at parse time
            warnings.simplefilter("ignore")
            tree = ast.parse(script_text)
    except (SyntaxError, ValueError):
        return None
    wanted = set(keys)
    deps: dict[str, set[str]] = {}
    live: set[str] = set()

    def loads(node) -> set[str]:
        found, stack = set(), [node]
        while stack:
            n = stack.pop()
            if isinstance(n, ast.Name) and not isinstance(n.ctx, ast.Store):
                found.add(n.id)
            elif isinstance(n, ast.Constant) and isinstance(n.value, str) and n.value in wanted:
                found.add("\0" + n.value)
            elif isinstance(n, ast.Attribute) and n.attr in wanted:
                found.add("\0" + n.attr)
            elif isinstance(n, ast.keyword) and n.arg in wanted:
                found.add("\0" + n.arg)
            stack += [c for c in ast.iter_child_nodes(n) if not isinstance(c, ast.stmt)]
        return found

    for stmt in ast.walk(tree):
        if not isinstance(stmt, ast.stmt):
            continue
        if isinstance(stmt, ast.Assign):
            targets = [_target_names(t) for t in stmt.targets]
            names = None if any(t is None for t in targets) else [n for t in targets for n in t]
        elif isinstance(stmt, (ast.AugAssign, ast.AnnAssign)) and getattr(stmt, "value", None) is not None:
            names = _target_names(stmt.target)
        else:
            names = None
        if names is not None:
            used = loads(stmt.value)
            for name in names:
                deps.setdefault(name, set()).update(used)
        else:
            live |= loads(stmt)
    todo = list(live)
    while todo:
        for dep in deps.get(todo.pop(), ()):
            if dep not in live:
                live.add(dep)
                todo.append(dep)
    return {k for k in keys if "\0" + k in live or k in live}


def unused_params(script_text: str, params: dict, instruction: str) -> list[str]:
    """Report-only check (never holds final_answer): numeric top-level keys of the task's params JSON that the
    instruction names but the final script never uses, either absent from its text or only read into variables that
    feed nothing (a value never reaching a call, a saved result or a condition). Values 0 and 1 are skipped: a
    horizon of 1 year or a zero cost is often correctly left out (three passing credit-VaR runs ignored
    horizon_years = 1)."""
    keys = [k for k, v in params.items() if isinstance(k, str) and isinstance(v, (int, float))
            and not isinstance(v, bool) and v not in (0, 1) and _named_in(instruction, k)]
    if not keys or not script_text.strip():
        return []
    live = _live_keys(script_text, keys)
    found = []
    for key in keys:
        in_text = re.search(r"(?<![\w])" + re.escape(key) + r"(?![\w])", script_text) is not None
        if not in_text or (live is not None and key not in live):
            found.append(f"check: params key '{key}' (named in the task) is never used in your script")
    return found


def output_state(out: pathlib.Path) -> tuple:
    """A cheap fingerprint of the output folder (names, sizes, modification times)."""
    try:
        return tuple(sorted((str(p.relative_to(out)), p.stat().st_size, p.stat().st_mtime_ns)
                            for p in out.rglob("*") if p.is_file() and p.name not in SCORER_FILES))
    except OSError:
        return ()


RETURN_MEAN_MSG = ("{name}: line {line} puts a RETURN mean into a loss-space VaR/ES ({expr}: mean + sigma * quantile, "
                   "with losses L = -r). The loss mean is mu_L = -mean(r): pass -{arg} (or the mean of the losses), "
                   "and print both VaR values to compare.")


def lint_return_mean_in_loss_var(name, tree, src):
    """6_9 (r69 evt-pot-var): VaR_p = mu_L + sigma_L * z_p on losses L = -r, given the mean of the RETURNS (wrong sign
    of the drift). Flags a call of a function whose result is `param0 + ... * <...ppf(...)>` (not negated afterwards)
    whose mean is a name about returns (not losses) that was not negated, in a script that negates returns into
    losses."""
    import ast

    if not re.search(r"loss\w*['\"]?\]?\s*=\s*-\s*\(?\s*\w", src, re.I):
        return []

    def quantile_term(node):
        return any(isinstance(x, ast.Call) and ast.unparse(x.func).split(".")[-1] in ("ppf", "isf")
                   for x in ast.walk(node))

    def returnish(node):
        """the returns name a mean argument is about, or None"""
        if isinstance(node, ast.Call) and ast.unparse(node.func).split(".")[-1] in ("mean", "average"):
            inner = node.args[0] if node.args else getattr(node.func, "value", None)
            return returnish_name(inner)
        return returnish_name(node)

    def returnish_name(node):
        text = ast.unparse(node) if node is not None else ""
        if not isinstance(node, (ast.Name, ast.Attribute, ast.Subscript)):
            return None
        low = text.lower()
        return text if re.search(r"ret", low) and "loss" not in low else None

    negated = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Assign) and isinstance(n.value, ast.UnaryOp) and isinstance(n.value.op, ast.USub):
            for t in n.targets:
                if isinstance(t, ast.Name):
                    negated.add(t.id)
    def loss_helper(node):
        return (isinstance(node, ast.Call) and node.args and ast.unparse(node.func).endswith("_var_es")
                and any(k.arg == "space" and isinstance(k.value, ast.Constant) and k.value.value == "losses"
                        for k in node.keywords))

    loss_space = set()
    for f in ast.walk(tree):
        if isinstance(f, ast.FunctionDef) and f.args.args:
            first = f.args.args[0].arg
            flipped = {x.operand.id for x in ast.walk(f) if isinstance(x, ast.UnaryOp)
                       and isinstance(x.op, ast.USub) and isinstance(x.operand, ast.Name)}
            for x in ast.walk(f):
                if (loss_helper(x) and isinstance(x.args[0], ast.Name) and x.args[0].id == first):
                    loss_space.add(f.name)  # passes its mean on to a helper in loss space
                value = x.value if isinstance(x, (ast.Return, ast.Assign)) else None
                if not (isinstance(value, ast.BinOp) and isinstance(value.op, ast.Add)
                        and isinstance(value.left, ast.Name) and value.left.id == first
                        and quantile_term(value.right)):
                    continue
                if isinstance(x, ast.Assign) and any(isinstance(t, ast.Name) and t.id in flipped for t in x.targets):
                    continue  # a return quantile turned into a VaR by its sign
                loss_space.add(f.name)
    flipped_calls = {id(x.operand) for x in ast.walk(tree) if isinstance(x, ast.UnaryOp) and isinstance(x.op, ast.USub)}
    out, seen = [], set()
    for n in ast.walk(tree):
        arg = None
        if (isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in loss_space and n.args
                and id(n) not in flipped_calls) or loss_helper(n):
            arg = n.args[0]
        if arg is None or (isinstance(arg, ast.Name) and arg.id in negated):
            continue
        what = returnish(arg)
        if what and n.lineno not in seen:
            seen.add(n.lineno)
            out.append(RETURN_MEAN_MSG.format(name=name, line=n.lineno, expr=ast.unparse(n)[:80],
                                              arg=ast.unparse(arg)))
    return out


MLE_TASK = re.compile(r"\bMLE\b|maximum[- ]likelihood", re.I)
MOMENT_FIT = re.compile(r"method[- ]of[- ]moments|moment[- ]match", re.I)
KURT_DF = re.compile(r"6(?:\.0*)?\s*/\s*\(?\s*\w+\s*\)?\s*\+\s*4|4(?:\.0*)?\s*\+\s*6(?:\.0*)?\s*/\s*\w")
LIKELIHOOD_FIT = re.compile(r"\.fit\s*\(|\bminimi[sz]e\w*\s*\(|\bmle\w*\s*\(|log_?lik|nll\b|neg_?log", re.I)
MLE_MSG = ("{name}: the task asks for an MLE fit, but the script estimates the parameters by the method of moments "
           "(degrees of freedom from the kurtosis) and fits nothing by likelihood: use scipy.stats.<dist>.fit(data) "
           "(MLE; e.g. stats.t.fit(r) -> df, loc, scale) and print the fitted parameters.")


def mle_method_problems(scripts, instruction: str) -> list[str]:
    """6_10 (r69 standard-var-methods): the task says MLE, the script took a Student-t's df from the excess kurtosis
    (method of moments) and called no likelihood fit at all, so every t VaR/ES was off by 2-7%."""
    if not MLE_TASK.search(instruction):
        return []
    found, fitted = [], False
    for path in scripts:
        try:
            src = pathlib.Path(path).read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        fitted = fitted or bool(LIKELIHOOD_FIT.search(src))
        if MOMENT_FIT.search(src) or ("kurtosis" in src.lower() and KURT_DF.search(src)):
            found.append(MLE_MSG.format(name=pathlib.Path(path).name))
    return [] if fitted else found[:1]
