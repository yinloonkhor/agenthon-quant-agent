"""Parsers for SEC filings delivered as task inputs (local files only, no network).

- Form 13F data sets (SUBMISSION, COVERPAGE, INFOTABLE, SUMMARYPAGE ... tab-separated): read_13f_table() reads one
  table as strings and copes with rows that carry more fields than the header names (the real COVERPAGE has columns
  some headers omit). amendment_kind() classifies a cover page; which filing wins is the task's rule, not ours.
  VALUE is in dollars for filings from 2023 on and in thousands of dollars before: check the period you are given.
- Form 4 (ownershipDocument XML): parse_form4() returns issuer, owners, transactions, holdings and footnotes, with
  numbers converted and the footnote ids attached to each row.
- Inline XBRL (10-K/10-Q .htm, or the filing's .zip): ixbrl_facts() returns every numeric fact with scale, sign and
  format applied, plus the text facts (dei:...), each with its period and dimensions.
"""
from __future__ import annotations

import csv
import pathlib
import re
import zipfile
import xml.etree.ElementTree as ET

import pandas as pd

KNOWN_13F_EXTRA = {
    "COVERPAGE": ["FORM13FFILENUMBER", "CRDNUMBER", "SECFILENUMBER", "PROVIDEINFOFORINSTRUCTION5",
                  "ADDITIONALINFORMATION"],
}


def read_13f_table(path, table=None):
    """One Form 13F data-set table as a DataFrame of strings (empty fields are ""; INFOTABLE VALUE is in dollars for
    filings from 2023 on, thousands of dollars before). Rows longer than the header get
    the official names of the missing trailing columns for known tables (COVERPAGE), otherwise EXTRA_1, EXTRA_2...
    Convert with to_number() and parse_sec_date()."""
    path = pathlib.Path(path)
    table = (table or path.stem).upper()
    with open(path, newline="", encoding="utf-8", errors="replace") as fh:
        rows = [r for r in csv.reader(fh, delimiter="\t", quoting=csv.QUOTE_NONE) if r]
    header = list(rows[0])
    while header and header[-1] == "":
        header.pop()  # a trailing tab
    width = max(len(header), *(len(r) for r in rows[1:])) if len(rows) > 1 else len(header)
    known = KNOWN_13F_EXTRA.get(table, [])
    names = header + [known[i] if i < len(known) else f"EXTRA_{i + 1}" for i in range(width - len(header))]
    body = [r + [""] * (width - len(r)) for r in rows[1:]]
    frame = pd.DataFrame([r[:width] for r in body], columns=names, dtype=str)
    unnamed = [c for c in names[len(header):] if c.startswith("EXTRA_") and (frame[c] == "").all()]
    return frame.drop(columns=unnamed)


def to_number(values):
    """Strings to numbers ("1,234" -> 1234.0); blanks and junk become NaN."""
    return pd.to_numeric(pd.Series(values, dtype=str).str.replace(",", "", regex=False).str.strip(), errors="coerce")


def parse_sec_date(values):
    """Dates written like 31-DEC-2025 (13F data sets) to Timestamps; safe to call twice (values already datetime64 are
    returned unchanged); blanks become NaT, and a one-line note is printed when non-blank values become NaT.
    Returns a Series of datetime64."""
    if pd.api.types.is_datetime64_any_dtype(values):  # 5_6: a second parse of a parsed column turned every date to NaT
        return values
    import datetime as _dt

    seq = values if isinstance(values, (pd.Series, pd.Index)) else pd.Series(values)
    present = pd.Series(seq).dropna()
    if len(present) and isinstance(present.iloc[0], _dt.date) \
            and present.map(lambda v: isinstance(v, _dt.date)).all():  # Timestamps or dates in an object column
        return pd.to_datetime(seq)
    s = pd.Series(values, dtype=str).str.strip().str.title()
    parsed = pd.to_datetime(s, format="%d-%b-%Y", errors="coerce")
    blank = s.isin(["", "Nan", "None", "Nat", "<Na>"])
    lost = int((parsed.isna() & ~blank).sum())
    if lost:
        sample = s[parsed.isna() & ~blank].iloc[0]
        print(f"parse_sec_date: {lost} of {len(s)} values became NaT (for example {sample!r}; expected 31-DEC-2025)")
    return parsed


def amendment_kind(is_amendment, amendment_type):
    """Classify a 13F cover page: "original", "restatement" (replaces the earlier report for that period),
    "new_holdings" (adds entries, for example holdings first filed confidentially) or "amendment_unspecified".
    Pass the raw fields: amendment_kind(row["ISAMENDMENT"], row["AMENDMENTTYPE"]); a bool (row["ISAMENDMENT"] == "Y")
    reads as "original"."""
    if str(is_amendment).strip().upper() != "Y":
        return "original"
    kind = str(amendment_type).strip().upper()
    if kind.startswith("RESTATEMENT"):
        return "restatement"
    if kind.startswith("NEW HOLDINGS"):
        return "new_holdings"
    return "amendment_unspecified"


# ---------------------------------------------------------------- Form 4

def _text(node):
    if node is None:
        return None
    value = node.find("value")
    raw = value.text if value is not None else node.text
    raw = (raw or "").strip()
    return raw or None


def _num(node):
    raw = _text(node)
    try:
        return float(raw.replace(",", "")) if raw is not None else None
    except ValueError:
        return None


def _footnotes(node):
    return sorted({f.get("id") for f in node.iter("footnoteId")}) if node is not None else []


def _flag(node):
    raw = _text(node)
    return None if raw is None else raw.lower() in ("1", "true", "y", "yes")


def _is_file(source):
    """True for a path to an existing file; False for document text (which may be too long to be a path)."""
    if isinstance(source, pathlib.Path):
        return source.is_file()
    if not isinstance(source, str) or "<" in source or len(source) > 4096:
        return False
    try:
        return pathlib.Path(source).is_file()
    except OSError:
        return False


def _ownership_document(source):
    raw = pathlib.Path(source).read_bytes() if _is_file(source) else source
    text = raw.decode("utf-8", errors="replace") if isinstance(raw, bytes) else str(raw)
    start, end = text.find("<ownershipDocument"), text.rfind("</ownershipDocument>")
    if start < 0 or end < 0:
        raise ValueError("no <ownershipDocument> found")
    return ET.fromstring(text[start:end + len("</ownershipDocument>")])


def parse_form4(source):
    """Parse a Form 4 (or 3/5) ownership document from a path or its text into a dict: issuer, owners, aff10b5One,
    transactions and holdings (non-derivative and derivative) with numbers converted, and footnotes. Keys: document_type,
    period_of_report, issuer, owners, aff10b5One, non_derivative_transactions, non_derivative_holdings,
    derivative_transactions, derivative_holdings and footnotes ({id: text}). Each row lists its footnote ids;
    transaction codes and the acquired (A) / disposed (D) flag are kept as written."""
    doc = _ownership_document(source)
    issuer = doc.find("issuer")
    owners = []
    for owner in doc.findall("reportingOwner"):
        rel = owner.find("reportingOwnerRelationship")
        owners.append({
            "cik": _text(owner.find("reportingOwnerId/rptOwnerCik")),
            "name": _text(owner.find("reportingOwnerId/rptOwnerName")),
            "is_director": _flag(rel.find("isDirector")) if rel is not None else None,
            "is_officer": _flag(rel.find("isOfficer")) if rel is not None else None,
            "is_ten_percent_owner": _flag(rel.find("isTenPercentOwner")) if rel is not None else None,
            "is_other": _flag(rel.find("isOther")) if rel is not None else None,
            "officer_title": _text(rel.find("officerTitle")) if rel is not None else None,
        })

    def transaction(t, derivative):
        row = {
            "security_title": _text(t.find("securityTitle")),
            "transaction_date": _text(t.find("transactionDate")),
            "form_type": _text(t.find("transactionCoding/transactionFormType")),
            "code": _text(t.find("transactionCoding/transactionCode")),
            "equity_swap": _flag(t.find("transactionCoding/equitySwapInvolved")),
            "shares": _num(t.find("transactionAmounts/transactionShares")),
            "price": _num(t.find("transactionAmounts/transactionPricePerShare")),
            "acquired_disposed": _text(t.find("transactionAmounts/transactionAcquiredDisposedCode")),
            "shares_owned_after": _num(t.find("postTransactionAmounts/sharesOwnedFollowingTransaction")),
            "direct_indirect": _text(t.find("ownershipNature/directOrIndirectOwnership")),
            "nature_of_ownership": _text(t.find("ownershipNature/natureOfOwnership")),
            "footnotes": _footnotes(t),
        }
        if derivative:
            row.update({
                "conversion_or_exercise_price": _num(t.find("conversionOrExercisePrice")),
                "exercise_date": _text(t.find("exerciseDate")),
                "expiration_date": _text(t.find("expirationDate")),
                "underlying_title": _text(t.find("underlyingSecurity/underlyingSecurityTitle")),
                "underlying_shares": _num(t.find("underlyingSecurity/underlyingSecurityShares")),
            })
        return row

    def holding(h, derivative):
        row = {
            "security_title": _text(h.find("securityTitle")),
            "shares_owned": _num(h.find("postTransactionAmounts/sharesOwnedFollowingTransaction")),
            "direct_indirect": _text(h.find("ownershipNature/directOrIndirectOwnership")),
            "nature_of_ownership": _text(h.find("ownershipNature/natureOfOwnership")),
            "footnotes": _footnotes(h),
        }
        if derivative:
            row.update({
                "conversion_or_exercise_price": _num(h.find("conversionOrExercisePrice")),
                "underlying_title": _text(h.find("underlyingSecurity/underlyingSecurityTitle")),
                "underlying_shares": _num(h.find("underlyingSecurity/underlyingSecurityShares")),
            })
        return row

    return {
        "document_type": _text(doc.find("documentType")),
        "period_of_report": _text(doc.find("periodOfReport")),
        "issuer": {"cik": _text(issuer.find("issuerCik")), "name": _text(issuer.find("issuerName")),
                   "symbol": _text(issuer.find("issuerTradingSymbol"))} if issuer is not None else {},
        "owners": owners,
        "aff10b5One": _flag(doc.find("aff10b5One")),
        "non_derivative_transactions": [transaction(t, False) for t in doc.findall("nonDerivativeTable/nonDerivativeTransaction")],
        "non_derivative_holdings": [holding(h, False) for h in doc.findall("nonDerivativeTable/nonDerivativeHolding")],
        "derivative_transactions": [transaction(t, True) for t in doc.findall("derivativeTable/derivativeTransaction")],
        "derivative_holdings": [holding(h, True) for h in doc.findall("derivativeTable/derivativeHolding")],
        "footnotes": {f.get("id"): " ".join("".join(f.itertext()).split()) for f in doc.findall("footnotes/footnote")},
    }


# ---------------------------------------------------------------- inline XBRL

IX = "{http://www.xbrl.org/2013/inlineXBRL}"
XBRLI = "{http://www.xbrl.org/2003/instance}"
XBRLDI = "{http://xbrl.org/2006/xbrldi}"
XSI_NIL = "{http://www.w3.org/2001/XMLSchema-instance}nil"
WORD_NUMBERS = {"no": 0, "none": 0, "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
                "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12}


def _inline_document(source):
    """Bytes of the inline XBRL document: from a .htm path, raw text/bytes, or a filing .zip (the largest .htm that
    contains an ix:header)."""
    if _is_file(source):
        path = pathlib.Path(source)
        if zipfile.is_zipfile(path):
            with zipfile.ZipFile(path) as z:
                candidates = []
                for info in z.infolist():
                    if info.filename.lower().endswith((".htm", ".html", ".xhtml")):
                        data = z.read(info)
                        if b"ix:header" in data:
                            candidates.append((len(data), data))
                if not candidates:
                    raise ValueError("no inline XBRL document in the zip")
                return max(candidates)[1]
        return path.read_bytes()
    return source.encode("utf-8") if isinstance(source, str) else source


def _number(text, fmt):
    fmt = (fmt or "").split(":")[-1]
    raw = " ".join(text.split())
    if fmt in ("fixed-zero", "fixedzero"):
        return 0.0
    if fmt in ("numwordsen", "num-word-en"):
        word = raw.lower().strip(" .")
        if word in WORD_NUMBERS:
            return float(WORD_NUMBERS[word])
    if fmt in ("num-comma-decimal", "numcommadecimal", "numdotcomma"):
        raw = raw.replace(".", "").replace(" ", "").replace(",", ".")
    else:
        raw = raw.replace(",", "").replace(" ", "")
    if raw in ("", "-", "—", "–"):
        return 0.0 if fmt else None
    try:
        return float(raw)
    except ValueError:
        return None


def ixbrl_facts(source):
    """Facts of an inline XBRL filing as a list of dicts: kind ("numeric" or "text"), name (for example
    "us-gaap:Revenues"), value (numeric facts: scale and sign applied, None when nil; text facts: the text, with
    continuedAt fragments joined), raw text, context, unit, decimals, scale, sign, format, period_start, period_end,
    instant, dimensions; the same name and context can appear twice at different precision, so keep the largest
    decimals. value applies the fact's sign attribute (sign="-" makes it negative); parentheses on the page are only
    display, so a PaymentsFor... fact shown as "(2,245)" can be positive. raw is the text as displayed; a text fact with
    an ixt date format has value YYYY-MM-DD, a ballot-box or fixed-true/false one a bool. Untagged tables
    (for example properties or officers) need pandas.read_html."""
    root = ET.fromstring(_inline_document(source))
    contexts = {}
    for ctx in root.iter(f"{XBRLI}context"):
        period = ctx.find(f"{XBRLI}period")
        dims = {m.get("dimension"): " ".join("".join(m.itertext()).split())
                for m in ctx.iter() if m.tag in (f"{XBRLDI}explicitMember", f"{XBRLDI}typedMember")}
        def part(tag):
            node = period.find(f"{XBRLI}{tag}") if period is not None else None
            return node.text.strip() if node is not None and node.text else None
        contexts[ctx.get("id")] = {"period_start": part("startDate"), "period_end": part("endDate"),
                                   "instant": part("instant"), "dimensions": dims}
    units = {}
    for unit in root.iter(f"{XBRLI}unit"):
        measures = [m.text.strip() for m in unit.iter(f"{XBRLI}measure") if m.text]
        units[unit.get("id")] = "/".join(measures)
    continuations = {c.get("id"): c for c in root.iter(f"{IX}continuation")}
    facts = []
    for el in root.iter():
        if el.tag not in (f"{IX}nonFraction", f"{IX}nonNumeric"):
            continue
        raw = "".join(el.itertext())
        seen, nxt = set(), el.get("continuedAt")
        while nxt and nxt in continuations and nxt not in seen:  # a text block split across the page
            seen.add(nxt)
            raw += " " + "".join(continuations[nxt].itertext())
            nxt = continuations[nxt].get("continuedAt")
        ctx = contexts.get(el.get("contextRef"), {"period_start": None, "period_end": None, "instant": None, "dimensions": {}})
        fact = {"kind": "numeric" if el.tag == f"{IX}nonFraction" else "text", "name": el.get("name"),
                "raw": " ".join(raw.split()), "context": el.get("contextRef"),
                "unit": units.get(el.get("unitRef"), el.get("unitRef")), "decimals": el.get("decimals"),
                "scale": el.get("scale"), "sign": el.get("sign"), "format": el.get("format"), **ctx}
        if fact["kind"] == "numeric":
            if el.get(XSI_NIL) == "true":
                value = None
            else:
                value = _number(raw, el.get("format"))
                if value is not None:
                    value *= 10 ** int(el.get("scale") or 0)
                    if el.get("sign") == "-":
                        value = -value
            fact["value"] = value
        else:
            fact["value"] = fact["raw"]
            if "date" in (el.get("format") or "").lower():  # 5_12: an ixt date transform: value is ISO
                fact["value"] = _ixt_date(fact["raw"], el.get("format")) or fact["raw"]
            elif _ixt_bool(fact["raw"], el.get("format")) is not None:  # 6_1: a check box is a bool
                fact["value"] = _ixt_bool(fact["raw"], el.get("format"))
        facts.append(fact)
    return facts


def _ixt_date(text, fmt):
    """ISO date (YYYY-MM-DD) of an iXBRL date fact's displayed text ("January 31, 2025", "31 January 2025",
    "01/31/2025" for a month-day-year format, "2025-01-31"), or None."""
    import pandas as pd

    clean = " ".join(str(text).replace("\u00a0", " ").split()).strip(" .")
    dayfirst = "day-month" in (fmt or "").lower() or "daymonth" in (fmt or "").lower()
    try:
        return pd.to_datetime(clean, dayfirst=dayfirst).strftime("%Y-%m-%d")
    except (ValueError, TypeError, OverflowError):
        return None


_BOX_TRUE, _BOX_FALSE = {"\u2612", "\u2611", "\u2713", "\u2714", "x", "true", "yes"}, {"\u2610", "false", "no", ""}


def _ixt_bool(text, fmt):
    """True/False of a boolean iXBRL text fact (ixt-sec:boolballotbox: a checked box is True, an empty one False;
    ixt:fixed-true / fixed-false), else None."""
    fmt = (fmt or "").lower()
    if "fixed-true" in fmt:
        return True
    if "fixed-false" in fmt:
        return False
    if "bool" not in fmt:
        return None
    raw = str(text).strip().lower()
    return True if raw in _BOX_TRUE else False if raw in _BOX_FALSE else None


def dei_cover(source):
    """Cover-page (dei:) facts of an inline XBRL filing as one dict: the undimensioned facts by local name
    ({"DocumentType": "10-K", "DocumentAnnualReport": True, "DocumentPeriodEndDate": "2025-01-31", ...}; check boxes
    as bools, dates ISO), plus "securities": one dict per listed class pairing the facts that share a context
    (Security12bTitle, TradingSymbol, SecurityExchangeName, member), and "by_symbol": TradingSymbol -> that dict.
    Returns the dict; fields missing from the filing are absent (never 0)."""
    out, groups = {}, {}
    for f in ixbrl_facts(source):
        if not (f["name"] or "").startswith("dei:"):
            continue
        local = f["name"].split(":", 1)[1]
        if f["dimensions"]:
            group = groups.setdefault(f["context"], {"member": ", ".join(f["dimensions"].values())})
            group.setdefault(local, f["value"])
        else:
            out.setdefault(local, f["value"])
    out["securities"] = list(groups.values())
    out["by_symbol"] = {g["TradingSymbol"]: g for g in groups.values() if "TradingSymbol" in g}
    return out


def clean_13f_rows(rows, filters=None, key="CUSIP",
                   sum_cols=("VALUE", "SSHPRNAMT", "VOTING_AUTH_SOLE", "VOTING_AUTH_SHARED", "VOTING_AUTH_NONE")):
    """13F information-table cleaning at row level BEFORE aggregation (option rows carry the underlying's CUSIP, so
    grouping first merges a Put or Call into the stock row): each raw row is counted under the first filter it fails,
    filters in order (default: blank id, SSHPRNAMTTYPE not SH, PUTCALL set, VALUE or SSHPRNAMT <= 0; pass your own
    list of (name, boolean mask) in the task's order), then the kept rows are grouped by key (sum_cols summed, other
    columns first in filing order). Returns (book, counts) with counts raw_rows, kept_rows and one count per filter."""
    import pandas as pd

    r = rows.copy()
    ids = r[key].astype(str).str.strip().replace({"nan": "", "None": ""})
    if filters is None:
        filters = [("blank_cusip", ids.eq("")),
                   ("nonsh", r["SSHPRNAMTTYPE"].astype(str).str.strip().str.upper().ne("SH")),
                   ("putcall", r["PUTCALL"].fillna("").astype(str).str.strip().ne("")),
                   ("nonpositive", (pd.to_numeric(r["VALUE"], errors="coerce") <= 0)
                    | (pd.to_numeric(r["SSHPRNAMT"], errors="coerce") <= 0))]
    alive = pd.Series(True, index=r.index)
    counts = {"raw_rows": len(r)}
    for name, mask in filters:
        hit = alive & pd.Series(mask, index=r.index).fillna(True).astype(bool)
        counts[name] = int(hit.sum())
        alive &= ~hit
    kept = r[alive]
    counts["kept_rows"] = len(kept)
    present = [c for c in sum_cols if c in kept.columns]
    agg = {c: "sum" for c in present}
    agg.update({c: "first" for c in kept.columns if c not in present and c != key})
    return kept.groupby(key, sort=False).agg(agg).reset_index(), counts
