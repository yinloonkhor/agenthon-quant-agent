---
name: backtesting
description: Trading-strategy backtests: signals and portfolios over time, timing and look-ahead, transaction costs, event studies, factor and Fama-MacBeth regressions, performance statistics. Use when a task builds signals or portfolios, computes strategy returns, Sharpe, drawdown or turnover, or runs an event study or factor regression.
---
# Backtesting and factor research: the process

## 1. Pin down before coding (one # comment each, quoting the task)
- Timeline: which date a signal is known, which return it earns, and the first period that gets a value. Read
  "valid when t >= N" literally (index N is the first, counted from 0) and print the first and last dates and the
  number of periods next to that rule.
- Window axis: "N months" or "N periods" counts the calendar (a missing period still takes its slot); "N valid
  observations" or "trading days" counts the filtered rows.
- Shift: shift a signal only when it is paired with a same-period return and the task says nothing else; never
  shift a window that already ends before the return (t-12..t-2 paired with month t) or a forward-looking column.
- Portfolio: weights (equal, value, long-short legs), rebalancing dates, and the cost formula.
- Statistics: return type (simple or log), annualization factor, Sharpe (risk-free rate, ddof), drawdown on the
  wealth path, regression windows, standard errors (classical, White, Newey-West with the stated lags).

## 2. Build in this order
1. Clean the data by the stated rules and print the count each rule removes.
2. Returns, then the signal with its window written as explicit indices.
3. Portfolio returns per period, then the statistics.
4. Outputs, sorted and formatted as the task says (ISO dates, column order).

## 3. Use the tested helpers (pass the conventions above as arguments)
- performance: helpers.performance.annualized_return (method), annualized_volatility (ddof), sharpe_ratio,
  sortino_ratio, max_drawdown, drawdowns, wealth, turnover
- regressions: helpers.regression.ols (classical, White or Newey-West errors), newey_west_mean, fama_macbeth
- data cleaning: helpers.data.read_table, dedupe, collapse_duplicates, winsorize
If the task gives its own formula, use the formula and print the helper's number next to yours.

## 4. Check before saving
- The first and last dates and the number of periods match the task's rule.
- Recompute one period by hand in a few lines (its signal, ranks, weights and return) and compare.
- Weights sum as stated at the step where the task states it; bucket sizes look right.
- Magnitudes: an annual Sharpe ratio above about 3, or a monthly return above about 50%, means a bug.

## 5. Common traps
- Shifting twice, or using information from after the trade date (look-ahead).
- Counting a window on the filtered rows when the task means the calendar, or the reverse.
- Renormalizing weights after a cap the task applies last.
