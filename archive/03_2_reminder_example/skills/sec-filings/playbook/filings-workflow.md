# Filings workflow
1. Inputs are local files; never fetch from EDGAR. Print a structural summary of each file (columns and row counts,
   a zip's file list, an XML's element counts), not raw XML, and count rows or facts after parsing.
2. Form 13F data sets (SUBMISSION, COVERPAGE, SUMMARYPAGE, INFOTABLE ...): helpers.sec.read_13f_table reads
   them as text. Join on ACCESSION_NUMBER. INFOTABLE VALUE is in dollars for filings from 2023 on and thousands
   of dollars before. Amendments: helpers.sec.amendment_kind labels restatements and new-holdings amendments.
   Apply the task's rule if it gives one. If it does not: per (CIK, period), order the filings by FILING_DATE,
   then AMENDMENTNO; the original sets the book, a RESTATEMENT replaces the whole book, and a NEW HOLDINGS
   amendment adds its rows (this is what the SEC amendment types mean). Map these steps to the task's action
   names, print the sequence per manager, and count every row you drop once, under the reason the task names.
3. Form 4: helpers.sec.parse_form4 gives transactions with codes (S = open-market sale, P = purchase, A, M, F,
   G ...), the acquired/disposed flag, shares, price, holdings after, footnote ids and the document-level
   aff10b5One flag. Per-row facts such as a 10b5-1 plan or a "$X to $Y" price range sit in that row's footnotes:
   read them from the footnote text (a regex). Use the task's rule for missing prices.
4. 10-K / 10-Q inline XBRL: helpers.sec.ixbrl_facts gives every tagged fact with period and dimensions. Pick the
   fact by name, period (duration start/end or instant) and an empty dimension set for consolidated totals; when
   the same fact appears twice at different precision, keep the larger decimals. The value applies the fact's
   sign attribute; parentheses on the page are only display. When a field name states a direction ("used in",
   "paid", "repurchased"), choose signed value or displayed magnitude once, apply it to every period and to any
   difference you report, and print the choice. Untagged tables (properties, executive officers, segment
   narratives) need pandas.read_html or BeautifulSoup on the .htm; use any parsing script the task ships.
5. Money strings such as "$653,201.93 M" or "(1,234)": parse with helpers.data.parse_amount and an explicit
   multiplier map; never let them become NaN silently. Count NaN after every conversion.
6. Check totals against the filing's own summary (13F SUMMARYPAGE table value total and entry count, balance
   sheet assets = liabilities + equity) before writing outputs.
