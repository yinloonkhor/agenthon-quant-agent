"""Loading and cleaning steps that tasks ask for one at a time, usually with a count of the rows each step removed.
Each cleaning function returns (frame, n_removed) and leaves the row order alone, so run the steps in the task's
order: "keep the last occurrence in file order" means dedupe before sorting, while "sort, then
drop_duplicates(keep='last')" means sort first (use a stable sort, kind="mergesort", so ties keep file order).
"""
from __future__ import annotations

import json
import pathlib
import re

import numpy as np
import pandas as pd


def read_table(path, na_values=None, **kwargs):
    """Read a data file by its extension (.csv/.txt, .tsv, .parquet/.pq/.pqt, .feather, .xlsx/.xls, .jsonl, .json; a
    .json that is not a list of records comes back as the parsed dict or list). na_values adds
    missing-value markers, for example (".",) for FRED downloads."""
    p = pathlib.Path(path)
    ext = p.suffix.lower()
    if ext in (".csv", ".txt"):
        return pd.read_csv(p, na_values=na_values, **kwargs)
    if ext == ".tsv":
        return pd.read_csv(p, sep="\t", na_values=na_values, **kwargs)
    if ext in (".parquet", ".pq", ".pqt"):
        return pd.read_parquet(p, **kwargs)
    if ext == ".feather":
        return pd.read_feather(p, **kwargs)
    if ext in (".xlsx", ".xls"):
        return pd.read_excel(p, na_values=na_values, **kwargs)
    if ext == ".jsonl":
        return pd.read_json(p, lines=True, **kwargs)
    if ext == ".json":
        obj = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(obj, list) and obj and all(isinstance(x, dict) for x in obj):
            return pd.DataFrame(obj)
        return obj
    raise ValueError(f"unknown file type {ext!r}")


def dedupe(frame, subset, keep):
    """Drop rows whose `subset` columns repeat, keeping the "first" or "last" occurrence in the CURRENT row order
    (sort before or after, as the task orders the steps); returns (frame, n_removed)."""
    if keep not in ("first", "last"):
        raise ValueError("keep must be 'first' or 'last'")
    out = frame.drop_duplicates(subset=subset, keep=keep)
    return out, len(frame) - len(out)


def collapse_duplicates(frame, subset, agg):
    """Replace each group of rows sharing `subset` by one row, with agg giving each other column's rule, for example
    {"price": "median"}; returns (frame, n_removed). Columns not named are dropped; groups keep first-appearance
    order."""
    out = frame.groupby(subset, sort=False, dropna=False, as_index=False).agg(agg)
    return out, len(frame) - len(out)


def drop_rows(frame, mask):
    """Drop the rows where the boolean mask is True (NaN in the mask counts as False); returns (frame, n_removed).
    A pandas mask must carry the frame's index; a list or array lines up by position."""
    if isinstance(mask, pd.Series):
        if not mask.index.equals(frame.index):
            raise ValueError("mask index differs from the frame index (built before a reset_index or filter?)")
        m = mask
    else:
        arr = np.asarray(mask)
        if arr.shape != (len(frame),):
            raise ValueError("mask length differs from the number of rows")
        m = pd.Series(arr, index=frame.index)
    m = m.astype(object).where(m.notna(), False).astype(bool)
    return frame.loc[~m], int(m.sum())


def abs_exceeds(frame, columns, threshold):
    """Row mask: True where any of `columns` has |value| > threshold. NaN never counts as exceeding."""
    values = frame[list(columns)].astype(float)
    return (values.abs() > threshold).fillna(False).any(axis=1)


def winsorize(values, lower, upper, method):
    """Clip values to their lower and upper quantiles (for example 0.01 and 0.99), computed over the non-NaN values
    with numpy's quantile method (for example "linear", the numpy and pandas default). NaN stays NaN. Apply per date
    with groupby(...).transform(lambda s: winsorize(s, ...)) for cross-sectional winsorizing."""
    s = pd.Series(values, dtype=float) if not isinstance(values, pd.Series) else values.astype(float)
    clean = s.dropna().to_numpy()
    if len(clean) == 0:
        return s
    lo, hi = np.quantile(clean, [lower, upper], method=method)
    return s.clip(lower=lo, upper=hi)


_AMOUNT = re.compile(r"^\s*(?P<neg1>[-+])?\s*(?P<open>\()?\s*(?P<neg2>[-+])?\s*[$€£¥]?\s*(?P<neg3>[-+])?\s*"
                     r"(?P<num>\d[\d,]*(?:\.\d*)?|\.\d+)\s*(?P<close>\))?\s*(?P<suffix>[A-Za-z%]+)?\s*(?P<close2>\))?\s*$")


def parse_amount(values, multipliers):
    """Money or number strings to floats: "$653,201.93 M" -> 653201.93 * multipliers["M"], "(1,234)" -> -1234,
    "-5%" -> -5 * multipliers["%"]. multipliers maps each allowed suffix to its factor, for example
    {"K": 1e3, "M": 1e6, "B": 1e9} ({} allows none); matching ignores case. Anything else becomes NaN, so count NaN
    after converting. Returns a float array."""
    mult = {k.lower(): float(v) for k, v in multipliers.items()}
    out = []
    for raw in np.atleast_1d(np.asarray(values, dtype=object)):
        if raw is None or (isinstance(raw, float) and np.isnan(raw)):
            out.append(np.nan)
            continue
        if isinstance(raw, (int, float, np.integer, np.floating)):
            out.append(float(raw))
            continue
        m = _AMOUNT.match(str(raw).replace("−", "-"))  # Unicode minus sign
        if not m or bool(m["open"]) != bool(m["close"] or m["close2"]):
            out.append(np.nan)
            continue
        x = float(m["num"].replace(",", ""))
        if m["suffix"]:
            factor = mult.get(m["suffix"].lower())
            if factor is None:
                out.append(np.nan)
                continue
            x *= factor
        if m["open"] or "-" in (m["neg1"], m["neg2"], m["neg3"]):
            x = -x
        out.append(x)
    return np.array(out, dtype=float)


def largest_remainder(weights, total):
    """Integers summing to `total`, proportional to weights (Hamilton's method): floor of each exact share, then one
    more unit to the largest remainders; equal remainders go to the earlier position."""
    w = np.asarray(weights, float)
    if np.any(w < 0) or w.sum() <= 0:
        raise ValueError("weights must be non-negative with a positive sum")
    exact = w / w.sum() * int(total)
    base = np.floor(exact + 1e-12).astype(int)
    left = int(total) - int(base.sum())
    order = np.argsort(-(exact - base), kind="stable")
    base[order[:left]] += 1
    return base


def audit(frame, keys=None, date_column=None):
    """A quick health report to print before cleaning: rows, NaN per column (only those with any), the number of rows
    repeating `keys`, and whether `date_column` is strictly increasing."""
    report = {"rows": len(frame)}
    nan = frame.isna().sum()
    report["nan_by_column"] = {k: int(v) for k, v in nan.items() if v}
    if keys is not None:
        report["duplicate_key_rows"] = int(frame.duplicated(subset=keys, keep="first").sum())
    if date_column is not None:
        d = pd.to_datetime(frame[date_column], errors="coerce")
        report["unparsed_dates"] = int(d.isna().sum() - frame[date_column].isna().sum())
        report["dates_strictly_increasing"] = bool(d.is_monotonic_increasing and d.is_unique)
    return report


def _times(frame, time_col, tz=None):
    t = pd.to_datetime(frame[time_col])
    if t.isna().any():
        raise ValueError(f"{time_col!r} has missing or unparsable timestamps: clean them first")
    if tz is not None:
        if t.dt.tz is None:
            raise ValueError(f"{time_col!r} is timezone-naive: localize it first, for example "
                             f"pd.to_datetime(df[{time_col!r}]).dt.tz_localize('UTC'), then pass tz={tz!r}")
        t = t.dt.tz_convert(tz)
    return t


def _clock(value):
    if isinstance(value, str):
        return pd.Timestamp(f"2000-01-01 {value}").time()
    if hasattr(value, "hour") and not isinstance(value, pd.Timestamp):
        return value
    raise ValueError(f"session bound {value!r} must be a time like '09:30' or datetime.time(9, 30)")


def session_filter(frame, time_col, start, end, inclusive="both", tz=None):
    """Keep the rows whose time of day in `time_col` lies in the daily window start..end (strings like "09:30" or
    datetime.time), with inclusive="both", "left", "right" or "neither"; a window with start > end wraps past
    midnight. Returns (frame, n_removed). tz (for example "America/New_York") converts tz-aware timestamps to that
    zone before taking the time of day; naive timestamps are used as they are (tz must then be None)."""
    if inclusive not in ("both", "left", "right", "neither"):
        raise ValueError("inclusive must be 'both', 'left', 'right' or 'neither'")
    lo, hi = _clock(start), _clock(end)
    clock = _times(frame, time_col, tz).dt.time
    after = clock >= lo if inclusive in ("both", "left") else clock > lo
    before = clock <= hi if inclusive in ("both", "right") else clock < hi
    keep = (after & before) if lo <= hi else (after | before)
    keep = keep.to_numpy()
    return frame.loc[keep], int((~keep).sum())


def resample_ohlcv(frame, time_col, freq, label="left", closed="left", columns=("open", "high", "low", "close", "volume"),
                   drop_empty=True):
    """Aggregate bars to a coarser frequency freq (a pandas offset such as "5min" or "1h"): open first, high max, low
    min, close last, volume sum, over bins labelled and closed on the "left" or "right" edge. Returns a DataFrame with
    `time_col` (the bin label) and the OHLCV columns, sorted by time. columns names the frame's open, high, low,
    close and volume columns in that order (volume None if absent); drop_empty=True drops bins with no rows."""
    if label not in ("left", "right") or closed not in ("left", "right"):
        raise ValueError("label and closed must each be 'left' or 'right'")
    names = list(columns)
    if len(names) != 5:
        raise ValueError("columns must name (open, high, low, close, volume); volume may be None")
    rules = dict(zip(names, ("first", "max", "min", "last", "sum")))
    rules.pop(None, None)
    missing = [c for c in rules if c not in frame.columns]
    if missing:
        raise ValueError(f"columns {missing} are not in the frame (pass columns=... with your names)")
    data = frame[list(rules)].copy()
    data.index = pd.DatetimeIndex(_times(frame, time_col))
    data = data.sort_index(kind="mergesort")
    counts = data.iloc[:, 0].resample(freq, label=label, closed=closed).size()
    out = data.resample(freq, label=label, closed=closed).agg(rules)
    if drop_empty:
        out = out.loc[counts.to_numpy() > 0]
    out.index.name = time_col
    return out.reset_index()


def complete_days(frame, time_col, n_bars, tz=None):
    """Keep only the calendar days (of `time_col`, in zone tz if given) that have exactly n_bars rows, for example
    78 five-minute bars for a full 09:30-16:00 session. Returns (frame, n_removed) with n_removed counting rows."""
    day = _times(frame, time_col, tz).dt.normalize()
    sizes = day.groupby(day).transform("size").to_numpy()
    keep = sizes == int(n_bars)
    return frame.loc[keep], int((~keep).sum())


def _parse_column(values, name, tz):
    try:
        t = pd.to_datetime(values, errors="coerce", format="mixed")
    except (ValueError, TypeError):
        # mixed UTC offsets (for example across a DST change) cannot share one fixed-offset zone
        t = pd.to_datetime(values, errors="coerce", format="mixed", utc=True)
    t = pd.Series(t, index=getattr(values, "index", None))
    if tz is not None:
        if t.dt.tz is None:
            raise ValueError(f"{name!r} is timezone-naive: localize it first or pass tz=None")
        t = t.dt.tz_convert(tz)
    return t


def _is_date_only(bound):
    import datetime as _dt
    if isinstance(bound, str):
        return ":" not in bound and pd.Timestamp(bound) == pd.Timestamp(bound).normalize()
    return isinstance(bound, _dt.date) and not isinstance(bound, _dt.datetime)


def _bound(bound, zone, name):
    b = pd.Timestamp(bound)
    if zone is not None and b.tzinfo is None:
        b = b.tz_localize(zone)
    elif zone is None and b.tzinfo is not None:
        raise ValueError(f"{name}={bound!r} is timezone-aware but the column is naive: pass a naive bound")
    elif zone is not None:
        b = b.tz_convert(zone)
    return b


def date_range_filter(df, column, start=None, end=None, end_inclusive_day=True, tz=None):
    """Keep rows with start <= df[column] <= end, where a date-only end ("2024-03-31" or a datetime.date, no time
    part) includes that whole day (rows < end + 1 day) when end_inclusive_day=True, a bound with a time is exact,
    and start is inclusive. Returns the filtered frame sorted ascending (stable) by the column. Column values may be
    strings, including tz-aware ones like "2024-03-31T15:59:00-04:00"; naive bounds are read in the column's zone
    (or tz, which converts the column first; with mixed UTC offsets and tz=None the column is parsed as UTC). Rows
    whose timestamp is missing or unparsable are dropped; end_inclusive_day=False makes a date-only end mean
    midnight (rows <= end 00:00)."""
    if column not in df.columns:
        raise ValueError(f"column {column!r} is not in the frame")
    t = _parse_column(df[column], column, tz)
    zone = t.dt.tz
    keep = t.notna()
    if start is not None:
        keep &= t >= _bound(start, zone, "start")
    if end is not None:
        e = _bound(end, zone, "end")
        if end_inclusive_day and _is_date_only(end):
            keep &= t < e.normalize() + pd.Timedelta(days=1)
        else:
            keep &= t <= e
    keep = keep.to_numpy()
    order = np.argsort(t[keep].to_numpy(), kind="mergesort")
    return df.loc[keep].iloc[order]


def _extreme_earliest(values, dates, decimals, which):
    if dates is None:
        if not isinstance(values, pd.Series):
            raise ValueError("pass dates, or a pandas Series whose index holds the dates")
        dates = values.index
    v = np.asarray(values, float).ravel()
    d = pd.to_datetime(pd.Series(np.asarray(dates)))
    if len(d) != len(v):
        raise ValueError(f"values has {len(v)} entries but dates has {len(d)}")
    ok = ~np.isnan(v) & d.notna().to_numpy()
    if not ok.any():
        raise ValueError("no non-missing values")
    v, d = v[ok], d[ok].reset_index(drop=True)
    order = np.argsort(d.to_numpy(), kind="mergesort")
    v, d = v[order], d.iloc[order].reset_index(drop=True)
    r = np.round(v, decimals) if decimals is not None else v
    target = r.max() if which == "max" else r.min()
    tied = np.flatnonzero(r == target)
    i = int(tied[0])
    return d.iloc[i], float(v[i]), int(len(tied))


def argmax_earliest(values, dates, decimals=None):
    """Date of the largest value with ties going to the EARLIEST date (after sorting by date ascending; decimals
    rounds the values first so float noise does not break ties, NaNs are skipped). Returns (date, value, n_tied)
    with the unrounded value at that date and the number of dates tied at the maximum. dates=None uses the index
    of a pandas Series."""
    return _extreme_earliest(values, dates, decimals, "max")


def argmin_earliest(values, dates, decimals=None):
    """Date of the smallest value with ties going to the EARLIEST date (after sorting by date ascending; decimals
    rounds the values first so float noise does not break ties, NaNs are skipped). Returns (date, value, n_tied)
    with the unrounded value at that date and the number of dates tied at the minimum. dates=None uses the index
    of a pandas Series."""
    return _extreme_earliest(values, dates, decimals, "min")


def session_grid(day, start="09:30", end="16:00", freq="1min", tz=None, label="start"):
    """Bar timestamps for one trading day from a fixed time grid (use it for a target day absent from the data);
    label="start" gives bar start times start, start + freq, ..., end - freq (the last bar starts freq before end),
    label="end" gives bar end times start + freq, ..., end. Returns a pandas DatetimeIndex (localized to tz, for
    example "America/New_York", when given)."""
    if label not in ("start", "end"):
        raise ValueError("label must be 'start' or 'end'")
    d = pd.Timestamp(day)
    if d.tzinfo is not None:
        d = d.tz_localize(None)
    d = d.normalize()
    lo, hi = _clock(start), _clock(end)
    t0 = d + pd.Timedelta(hours=lo.hour, minutes=lo.minute, seconds=lo.second)
    t1 = d + pd.Timedelta(hours=hi.hour, minutes=hi.minute, seconds=hi.second)
    if t1 <= t0:
        raise ValueError(f"end {end!r} must be after start {start!r}")
    grid = pd.date_range(t0, t1, freq=freq, inclusive="left" if label == "start" else "right")
    return grid.tz_localize(tz) if tz is not None else grid


_WORD = re.compile(r"[A-Za-z0-9$]+(?:'[A-Za-z0-9]+)*")


def word_tokens(text, lower=True):
    """Word tokens by the regex [A-Za-z0-9$]+(?:'[A-Za-z0-9]+)*, so punctuation never hides a word ("bullish!" ->
    "bullish", "'great'" -> "great"), inner apostrophes stay ("don't"), "$" stays ("$AAPL") and hyphens split
    ("well-known" -> "well", "known"). Returns a list of strings, lowercased when lower=True."""
    if text is None or (isinstance(text, float) and np.isnan(text)):
        return []
    words = _WORD.findall(str(text))
    return [w.lower() for w in words] if lower else words


_LEX_TOKEN = re.compile(r"\b\w+\b")


def lexicon_score(text, positive, negative):
    """Lexicon sentiment, the default when a task gives positive/negative word lists but no formula: the NET COUNT
    = (occurrences of positive words) - (occurrences of negative words), every occurrence counted, no
    normalisation (not /(pos+neg), not /words), no negation flipping. Whole-word matching on lowercased
    regex word tokens \\b\\w+\\b (the scikit-learn CountVectorizer / nltk-regexp convention: "bullish!" -> "bullish",
    "$long" -> "long", "don't" -> "don", "t"); never substring tests (`w in text` lets "long" hit "along" and "gain"
    hit "again" and inflates scores several-fold). A lexicon entry with a space or hyphen is matched as a
    whole phrase. Returns an int; a word in both lists counts both ways. Normalise afterwards only if stated."""
    if isinstance(positive, str) or isinstance(negative, str):
        raise ValueError("positive and negative must be collections of words, not a single string")
    if text is None or (isinstance(text, float) and np.isnan(text)):
        return 0
    low = str(text).lower()
    tokens = _LEX_TOKEN.findall(low)

    def hits(words):
        n = 0
        singles = set()
        for w in {str(w).lower().strip() for w in words}:
            if not w:
                continue
            if _LEX_TOKEN.fullmatch(w):
                singles.add(w)
            else:  # phrase or entry with punctuation: whole-phrase match
                n += len(re.findall(r"(?<!\w)" + re.escape(w) + r"(?!\w)", low))
        return n + sum(t in singles for t in tokens)

    return hits(positive) - hits(negative)


def parse_dates_once(series_or_frame, column=None, formats=None, utc=None):
    """Parse dates once: values already datetime64 pass through unchanged (re-parsing a parsed column turned every
    value into NaT); strings are parsed with the explicit formats, tried in order (else pandas' default inference,
    which wants one consistent format; formats="mixed" for mixed ones); a one-line note is printed whenever values
    become NaT. Returns the parsed Series, or for a frame (with column) a
    copy of the frame with that column parsed. Numbers are refused: epoch values need pd.to_datetime(x, unit=...)."""
    is_frame = isinstance(series_or_frame, pd.DataFrame)
    if is_frame:
        if column is None:
            raise ValueError("a frame needs column=<name of the date column>")
        values = series_or_frame[column]
    else:
        values = series_or_frame if isinstance(series_or_frame, pd.Series) else pd.Series(series_or_frame)
    if pd.api.types.is_datetime64_any_dtype(values):
        parsed = values
    else:
        if pd.api.types.is_numeric_dtype(values) and not pd.api.types.is_bool_dtype(values):
            raise ValueError("numeric values: for epoch times use pd.to_datetime(values, unit='s' or 'ms')")
        fmts = [formats] if isinstance(formats, str) else list(formats or [None])
        parsed = None
        for fmt in fmts:
            try:
                attempt = pd.to_datetime(values, format=fmt, errors="coerce", utc=bool(utc))
            except (ValueError, TypeError):
                # mixed UTC offsets cannot share one fixed-offset zone without utc=True
                attempt = pd.to_datetime(values, format=fmt, errors="coerce", utc=True)
            attempt = pd.Series(attempt, index=values.index)
            parsed = attempt if parsed is None else parsed.fillna(attempt)
        given = int(values.notna().sum())
        lost = given - int(parsed.notna().sum())
        if lost:
            name = column if column is not None else (values.name if values.name is not None else "values")
            what = f"all {given}" if lost == given else f"{lost} of {given}"
            print(f"parse_dates_once: {what} non-missing values of {name!r} became NaT "
                  f"(formats={formats!r}); check the format before going on")
    if is_frame:
        out = series_or_frame.copy()
        out[column] = parsed
        return out
    return parsed


def _plain(value):
    """numpy/pandas values to plain Python numbers, lists and dicts (never strings for numbers)."""
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (pd.Series, pd.Index)):
        return [_plain(v) for v in value.tolist()]
    if isinstance(value, pd.DataFrame):
        return [_plain(r) for r in value.to_dict(orient="records")]
    if isinstance(value, np.ndarray):
        return _plain(value.tolist())
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    raise TypeError(f"cannot store a {type(value).__name__} in JSON: convert it to a number, list or string first")


def update_json(path, key_path, value):
    """Set one nested key in a JSON file and write it back atomically, so a script can save each result as soon as
    it is computed; key_path is "a.b.c" or a tuple ("var", "0.99") for keys that contain dots, the file starts as {}
    when missing, and numpy scalars and arrays are stored as plain numbers and lists (never strings). Returns the
    whole updated dict."""
    import os
    import tempfile

    p = pathlib.Path(path)
    keys = key_path.split(".") if isinstance(key_path, str) else [str(k) for k in key_path]
    if not keys or any(k == "" for k in keys):
        raise ValueError(f"bad key_path {key_path!r}")
    data = json.loads(p.read_text(encoding="utf-8")) if p.exists() and p.stat().st_size else {}
    if not isinstance(data, dict):
        raise ValueError(f"{p} holds a {type(data).__name__}, not a JSON object")
    node = data
    for i, k in enumerate(keys[:-1]):
        node = node.setdefault(k, {})
        if not isinstance(node, dict):
            raise ValueError(f"{'.'.join(keys[:i + 1])} is a {type(node).__name__}, not an object")
    node[keys[-1]] = _plain(value)
    p.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=p.parent, prefix=f".{p.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2)
        os.replace(tmp, p)
    except BaseException:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise
    return data
