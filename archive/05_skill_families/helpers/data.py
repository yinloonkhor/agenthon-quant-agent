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
