# Backtest and research workflow
1. Build the timeline first: signal date, trade date, holding period, and the first usable return date. Decide
   from the task's definitions whether a signal needs a shift (see conventions): never shift a series that is
   already forward-looking.
2. Implement estimators exactly as defined (regression window, standardization with the stated degrees of
   freedom, standard-error corrections with the stated lag and kernel). Follow named protocols literally:
   an expanding-window out-of-sample forecast uses only information strictly before the forecast date, and a
   two-pass regression builds its statistics from the series of per-period estimates. "Before the forecast date"
   means the information available at the forecast time as the task defines it.
   Count windows, burn-in periods and event offsets on the axis the task names. "The most recent N valid
   observations", "trading days" or "valid rows" means index the filtered series; "N months" or "N periods of
   the panel" means index the full calendar, where a missing period still occupies its slot. Event windows
   count the trading days of the merged inputs unless the task says calendar days. If the task names neither,
   print the reading you chose. State whether "after N" means index >= N or index > N, and test that the
   first forecast date is the one that reading gives.
3. Quantile or bucket sorts: use the task's breakpoint rule; if it gives none, rank-based assignment with an
   explicit stable tie-break. Check the bucket sizes.
4. Output tables: sort and format as the task says (sort keys, ISO date formats, one row per entity and
   period, empty cells where the task says so).
5. Recompute one date or one row by hand with a separate simple implementation and compare.
6. Verdict or summary flags are computed from the comparisons the task defines, not set by hand.
