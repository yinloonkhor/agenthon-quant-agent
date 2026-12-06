# Backtesting and factor research notes

- Timing comes from the task's own definitions. A signal known at the close of t may only earn returns after t,
  so shift it when the task pairs it with a return series that starts at t (same-row close-to-close returns) and
  says nothing else. Do NOT shift when the input is already forward-looking (a column such as ret_lead1m, a
  forward_returns table, "the month t+1 return"), when the signal's own window already ends before the return it
  is paired with (a sum over t-12..t-2 paired with the month-t return), or when the task says the trade opens at
  the signal time: a second shift lags the signal twice. Check by printing the first signal date next to the first return it earns.
- Align dates across inputs before computing; state how missing values are handled.
- Simple vs log returns: use what the task says. Annualize with the stated factor (usually 252
  trading days, 12 months). When the task leaves a performance convention open, use the common reading and print
  it: Sharpe = mean * periods / (std(ddof=1) * sqrt(periods)) with a zero risk-free rate, drawdown on the wealth
  path starting at 1.0 as a positive magnitude.
- Compute drawdown from the cumulative wealth curve, not from returns directly.
- Transaction costs follow the task's formula: one-way (0.5 * sum |dw|) or two-way (sum |dw|) turnover, on weights
  or on traded notional (|d shares| * price), first-period turnover as stated. Without a formula, cost = rate *
  sum of absolute weight changes.
- Weights: check the sum the task states at the step where it states it (for example to 1 or net to 0), and respect
  any caps. Do not renormalize after a later cap or shrink unless the task says so.
- Check by recomputing one date by hand and by confirming the Sharpe ratio uses the stated
  risk-free handling.
