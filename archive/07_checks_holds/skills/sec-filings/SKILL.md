---
name: sec-filings
description: SEC filings and company fundamentals offline: 13F data sets and amendments, Form 4 insider transactions, 10-K/10-Q/8-K inline XBRL facts, HTML tables and text, financial-statement metrics and year-over-year comparisons, fund holdings files. Use when the inputs are SEC or EDGAR filings, company reports or fund holdings.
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
- An XBRL fact with dimensions taken for a consolidated total: consolidated totals need the empty dimension set.
- Per-row facts (a 10b5-1 plan, a price range) live in that row's footnotes, read from the footnote text.
<!-- noindex -->

## 6. Form 4 and 13F details
- Form 4 transaction codes: P open-market purchase, S sale, A grant or award, M option exercise or conversion,
  F tax withholding (shares delivered to pay tax), G gift. The acquired/disposed flag (A or D) gives the
  direction, not the code. Value = shares x price per share (a grant or gift often has price 0). Keep the
  non-derivative and derivative tables separate unless the task combines them.
- 13F INFOTABLE: SSHPRNAMTTYPE is SH (shares) or PRN (principal amount); do not add shares to principal. Rows with
  PUTCALL set are options: exclude them or keep them separate, as the task says. Aggregate a security by CUSIP
  across a manager's rows (other-manager splits and voting columns repeat it), after the amendment rule.
- Rankings: the task's rule wins. Otherwise a rank column in a sorted table is the position 1..N after the sort
  (value descending, tie-break CUSIP or id ascending); rank(method='min', ascending=False) only when the task says
  ties share a rank. Print any ties at the cut.
- Amendment chain per (CIK, period): sort by filing date, then amendment number; the original or a RESTATEMENT
  replaces the book, NEW HOLDINGS appends; then aggregate duplicate CUSIPs.
- Holdings analytics (task definition wins) per (manager, period): w = value / total value; HHI = sum w^2;
  effective names = 1 / HHI; turnover = 0.5 sum |w_t - w_t-1| over the union of securities (missing = 0);
  overlap(i, j) = sum min(w_i, w_j).
- Text facts (dei, company name, fiscal period): copy the reported string verbatim, stripping only outer spaces.

## 7. 10-K/10-Q and fund holdings (the task's definition wins)
- Prefer ixbrl_facts over tables: select by us-gaap name, period (duration start/end or instant) and an empty
  dimension set for consolidated totals. value already has scale and sign applied; decimals="-6" means rounded to
  millions, still in units. Fallback pandas.read_html: read the unit in the header ("in thousands", "in millions");
  in tables (read_html fallback), parentheses mean negative; ixbrl values are already signed.
- Year-over-year change = (cur - prior) / |prior|. Fiscal year = the filing's period end, not the calendar year.
- .gz or .zip inputs: gzip.open / zipfile.ZipFile (ixbrl_facts reads a filing .zip directly).
- Text answers: find the Item heading (Item 1A Risk Factors, Item 7 MD&A) and search only that section.
- Holdings spreadsheets: skip rows until the column-header row; weights may be percent (sum ~100); match securities
  on ticker, CUSIP or ISIN.
- Direction words ("used in", "paid") with no sign stated: report the XBRL-signed value (NetCashProvidedByUsedIn...
  is negative for outflows). Reported percents and per-share figures as printed (5.3 means 5.3%) unless the task asks for
  decimals; ratios you compute (YoY, weights) are decimals unless stated.
- Per-class or per-listing facts (Security12bTitle, TradingSymbol) are dimensioned: match them by the
  TradingSymbol in the same context, not by an empty dimension set.
<!-- /noindex -->
<!-- noindex -->
## Notes from my own past mistakes
- Do not assume all data is in XBRL: if a fact is not found in XBRL, fall back to searching the plain text (tags removed, entities decoded) for the field's label words; check whether the XBRL lookup returned None.
- For numbers taken from text, always inspect the surrounding text for multipliers (phrases like "in millions", "in thousands") and apply them to the raw numbers.
- When merging duplicate CUSIP rows, sum every numeric field (value, shares, voting authority) and check that the summed values equal the sum of the raw rows.
- Cover-page fields (document type, period end, check boxes, each security's 12(b) title by trading symbol): helpers.sec.dei_cover(filing). Untagged tables (properties, officers): search the rows by label with pandas.read_html early; save found fields in batches and never default a field to 0.
- 13F: option rows (PUTCALL set) carry the underlying's CUSIP; apply every row filter to the raw rows before grouping by CUSIP (helpers.sec.clean_13f_rows), never group first.
<!-- /noindex -->
