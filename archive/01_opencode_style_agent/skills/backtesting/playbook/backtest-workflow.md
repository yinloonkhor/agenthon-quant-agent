# Backtest and research workflow
1. Build the timeline first: signal date, trade date, holding period, and the first usable return date.
   Signals shift before use.
2. Implement estimators exactly as defined (regression window, standardization with the stated degrees of
   freedom, standard-error corrections with the stated lag and kernel). Follow named protocols literally:
   an expanding-window out-of-sample forecast uses only information strictly before the forecast date, and a
   two-pass regression builds its statistics from the series of per-period estimates.
   Define windows and burn-in periods on the calendar axis (all periods in the panel), never on the
   filtered list of valid observations: filtering changes which period is the N-th. State whether
   "after N" means index >= N or index > N, and test that the first forecast date equals the calendar
   date N periods in.
3. Quantile or bucket sorts: use rank-based assignment with an explicit stable tie-break, and check the
   bucket sizes.
4. Output tables: sort and format as the task says (sort keys, ISO date formats, one row per entity and
   period, empty cells where the task says so).
5. Recompute one date or one row by hand with a separate simple implementation and compare.
6. Verdict or summary flags are computed from the comparisons the task defines, not set by hand.
