---
name: sec-filings
description: Parsing SEC filings offline: 13F data sets and amendments, Form 4 insider transactions, 10-K/10-Q/8-K inline XBRL facts and HTML tables. Use when the inputs are SEC or EDGAR filings.
---
# SEC filings: the process

## 1. Pin down before coding (one # comment each, quoting the task)
- Which filings and which fields; the period of each fact (duration start and end, or instant).
- Units: dollars or thousands (13F VALUE is dollars from 2023 on, thousands before); the sign rule for fields that
  state a direction ("used in", "paid", "repurchased").
- Amendments and duplicates: the task's rule, or else the SEC meaning (the original sets the book, a RESTATEMENT
  replaces it, a NEW HOLDINGS amendment adds rows).
- What counts as a drop, and the reason name the task wants for each drop.

## 2. Build in this order
1. Read each file and print its structure (columns and row counts, element counts), not raw XML.
2. Parse to tables, then filter and join (13F on ACCESSION_NUMBER), counting every row dropped once, by reason.
3. Compute the fields, then the outputs.

## 3. Use the tested helpers
- helpers.sec: read_13f_table, amendment_kind, parse_form4 (transactions, codes, footnotes), ixbrl_facts (every
  tagged fact with period and dimensions), parse_sec_date, to_number
- money strings such as "$653,201.93 M" or "(1,234)": helpers.data.parse_amount with an explicit multiplier map

## 4. Check before saving
- Totals against the filing's own summary (13F SUMMARYPAGE value total and entry count; assets = liabilities +
  equity).
- No NaN left after a conversion that should not produce one; count them after every conversion.

## 5. Common traps
- Fetching from EDGAR: inputs are local files only.
- An XBRL fact with dimensions taken for a consolidated total; keep the empty dimension set.
- Per-row facts (a 10b5-1 plan, a price range) live in that row's footnotes, read from the footnote text.
