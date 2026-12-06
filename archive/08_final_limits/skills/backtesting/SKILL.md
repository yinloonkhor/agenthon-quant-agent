---
name: backtesting
description: Trading-strategy backtests and trading data: signals and portfolios over time, timing and look-ahead, transaction costs, execution and TCA (fills, participation caps, slippage, VWAP, intraday volume schedules, Almgren-Chriss optimal execution), bid-ask quotes, trades-and-quotes microstructure (trade classification, effective and realized spreads), order-book and order-flow signals, split and dividend price adjustment, performance statistics and Brinson attribution; a specialist skill extends it for event studies and test statistics. Use when a task builds signals or portfolios, computes strategy returns, Sharpe, drawdown or turnover, attributes performance, or analyses trades, executions or events.
---
# Backtesting and factor research: the process

## 1. Pin down before coding (one # comment each, quoting the task)
- Timeline: which date a signal is known, which return it earns, and the first period that gets a value. Read
  "valid when t >= N" literally (index N is the first, counted from 0); for a rolling window the task's wording
  decides ("from month N onward" may mean index N-1). Print the first output row, the last date and the number of
  periods next to that rule.
- Window axis: "N months" or "N periods" counts the calendar (a missing period still takes its slot); "N valid
  observations" or "trading days" counts the filtered rows.
- Shift: shift a signal only when it is paired with a same-period return and the task says nothing else; never
  shift a window that already ends before the return (t-12..t-2 paired with month t) or a forward-looking column.
<!-- noindex -->
  The same in evaluation: an IC, hit rate or P&L pairs prediction[t] with an already-forward target[t]
  (*_fwd, *_lead, shift(-1)), never target[t+1].
- Walk-forward / rolling fits (regression, PCA, z-scores): train on rows t-W..t-1 only, transform row t with the
  training mean, std (state ddof) and loadings, apply the sign rule, predict at t (helpers.regression.walk_forward).
  Every component a formula names (adds, cancels, market orders; both sides) goes in.
<!-- /noindex -->
- Portfolio: weights (equal, value, long-short legs), rebalancing dates, and the cost formula.
- Statistics: return type (simple or log), annualization factor, annualized return as the task says (arithmetic
  mean * periods, geometric, or the calendar span in days/365.25), Sharpe (risk-free rate, ddof), drawdown on the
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
- Magnitudes: an annual Sharpe ratio above about 3, or a monthly return above about 50%, suggests a bug unless the
  data are synthetic.

## 5. Common traps
- Shifting twice, or using information from after the trade date (look-ahead).
- Counting a window on the filtered rows when the task means the calendar, or the reverse.
- Renormalizing weights after a cap the task applies last.
<!-- noindex -->

## 6. Trade ledger and rebalancing
- Event-driven ledger: signal on the close of t, fill at the open of t+1 unless the task says otherwise; whole
  shares (floor of cash / price); update cash and shares with fees in the stated order; check exits in the stated
  priority (stop before signal unless told); track the peak from entry; force-close at the last bar; save a trades
  table (entry, exit, shares, pnl). Returns from the equity path: E_t / E_{t-1} - 1, first row dropped (not 0)
  unless stated; drawdown on the emitted equity rows.
- Annualized return undefined: print mean * periods and CAGR; save the one the wording implies and say which. Trend signal undefined: sign(EMA_fast - EMA_slow), 0 while either is NaN.
- Compound returns for total return and drawdown (prod(1 + r) - 1), never a sum of simple returns. Regressions:
  helpers.regression.ols, or check lstsq coefficient order (intercept first) and that R^2 is in [0, 1].
- A target day absent from the data (an order day, a forecast day): build its bars from a time grid
  (helpers.data.session_grid), not from data rows. Word-list sentiment: regex tokens so punctuation does not hide
  words (helpers.data.word_tokens, lexicon_score = positive minus negative count) unless the task defines it.
- Panels (id, date): per date, sub = df[df.date == t].set_index(id) and do every lookup on sub (never .loc ids on a
  row-number index); cast ids to the stated type (int) before sorting, merging or tie-breaks
  (helpers.performance.ema).
- Rebalancing: weights set at t earn the return of t+1 and drift until the next rebalance (a return column that is
  already forward-looking is not shifted again); costs only on rebalance dates. Turnover: the task's definition
  wins; common variants: sum |dw| or sum |dw| / 2 (helpers.performance.turnover with halve).
- GARCH in a backtest (the task's mean model and scaling win): res = arch_model(100*r, mean='Constant',
  vol='GARCH', p=1, q=1).fit(disp='off'); sigma_t = res.conditional_volatility / 100, omega / 1e4; cross-check
  helpers.garch.garch11_fit(r, 'constant', 'backcast') (same parameters and sigma path to about 1e-4).

## 7. Cash ledger and ordering
- Hedging or cash-constrained simulations: each period, accrue interest on the cash balance first, then add income
  and dividends, then do the trades with their fees, and settle everything at the terminal date (unless the task
  gives another order). Print the ledger for the first two periods and check cash + positions = equity.
- Ranks and sorts: the task's rule wins. Use a stable sort with an explicit tie-break (sort_values on [key, id],
  id ascending); a rank column in a sorted output table is then the position 1..N; rank(method="min",
  ascending=False) only when the task says ties share a rank. Print any ties near a bucket or top-N cut.
<!-- /noindex -->
<!-- noindex -->

## 8. Execution, adjustment, attribution, order flow (the task's definition wins)
- Fills: per bucket fill = min(remaining, cap * bucket market volume); carry the rest; stop at zero. Shortfall bps
  = side * (avg fill - arrival) / arrival * 1e4 (side +1 buy, -1 sell); VWAP slippage the same vs interval VWAP.
  Empty buckets stay as rows; the last ends at the order end. "First quote at or after t": searchsorted(side=
  'left') on the named time column. Mid = (bid + ask) / 2; spread cost = side * (fill - mid) per share. Quotes to
  trades: merge_asof backward on sorted keys, allow_exact_matches=False (strictly before; see Trades and quotes).
- Volume profile: share per bin = bin volume / day volume, averaged over the trailing N days before the day
  (walk-forward); schedule = quantity * share rounded by helpers.data.largest_remainder so it sums to quantity.
  Bars are stamped at the bar start unless stated (helpers.data.resample_ohlcv, session_filter).
- Splits (a new for b old): prices strictly before the ex-date times b/a, volume times a/b. Cash dividend D:
  the task's definition wins; common variants: factor 1 - D / previous close (CRSP/Yahoo), P_ex / (P_ex + D)
  (exact total return), or subtract D. Factors multiply backward across events.
- Brinson-Fachler per period: allocation (wp - wb)(Rb_i - Rb), selection wb (Rp_i - Rb_i), interaction
  (wp - wb)(Rp_i - Rb_i); the three sum to Rp - Rb (assert it). BHB uses Rb_i in allocation (same total). Linking
  over periods: the task's method (arithmetic sum, Carino or geometric).
- OFI: a task flow definition (adds, cancels, market orders by level) replaces this.
  Default Cont-Kukanov-Stoikov, level 1: e_n = 1{Pb_n >= Pb_{n-1}} qb_n - 1{Pb_n <= Pb_{n-1}} qb_{n-1} -
  1{Pa_n <= Pa_{n-1}} qa_n + 1{Pa_n >= Pa_{n-1}} qa_{n-1}; sum over the interval. A next-period return target is
  shift(-1) with the last row dropped.
- Almgren-Chriss: eta~ = eta - gamma tau / 2; cosh(kappa tau) = 1 + tau^2 lambda sigma^2 / (2 eta~) (continuous
  approx kappa^2 = lambda sigma^2 / eta~); x_j = X sinh(kappa (T - t_j)) / sinh(kappa T), n_j = x_{j-1} - x_j.
  E[cost] = 0.5 gamma X^2 + epsilon sum |n_j| + (eta~ / tau) sum n_j^2; Var = sigma^2 tau sum x_j^2 (j = 1..N).
  Check sum n_j = X; lambda -> 0 gives TWAP (equal trades X / N).
- Trades and quotes: match each trade to the prevailing quote (merge_asof backward, quotes strictly before the
  trade unless the task says otherwise). Lee-Ready: price above mid = buy, below = sell, at mid use the tick test
  (uptick buy, downtick sell, zero tick: last nonzero change). With D = +1 buy / -1 sell and mid M:
  effective spread = 2 D (P - M) / M, realized spread = 2 D (P - M_later) / M (M_later e.g. 5 minutes on),
  price impact = effective - realized; quoted spread = (ask - bid) / M. The task's definitions win.
<!-- /noindex -->

<!-- noindex -->
## Notes from my own past mistakes
- Regressions: take intercept and slopes by name (helpers.regression.ols_named), never by unpacking lstsq output.
- Cash books: every trade moves cash by -(shares x price) - fee (helpers.performance.cash_ledger).
- Causality: every statistic (mean, std, PCA, betas) comes from the training window only; apply the fitted transform to the test point, never refit on a window that includes it. Fix a PCA sign against a known training variable.
- Timing: a signal from returns up to t-1 trades at t and earns day t's return; weights set at the close of t earn from t+1; hold weights between rebalances; never lag twice (a forward-looking target is compared at the same t). Check the indices on a length-10 example.
- Use each side's own columns (bid inputs for bids, ask for asks) unless the task says to share them.
- Compute cumulative columns after the final ascending-time sort; after an integer allocation assert the total and no negatives.
- Evaluate every candidate model on the same windows (one pure function per model).
- Burn-in: the Nth month is the Nth distinct date of the raw panel, indexed before any filtering.
- Never round CSV numbers (no float_format). Key per-asset values by asset name; never pair lists by position.
- Follow stated definitions, counts, cleaning order and formulas literally (same grouping, no extra filter or factor); an explicit sizing sentence beats a params cap.
- Clean first, then cut to the 'most recent N'; metrics and event counts cover only days with a full signal window, never warm-up rows; a last row with no forward return is not a rebalance.
- An exit at t fills at t+1: skip entries that day; no overlapping positions, no SELL before a BUY, no SELL and BUY on one date. trade_num starts at 1.
- Sizing and Kelly simulations: the portfolio return is f r (plus fees the task names); add no cash leg at rf and subtract no risk-free rate unless the task says so.
- Z-scoring before PCA or another scikit-learn-style step with no ddof given: use ddof=0 (StandardScaler), state it, and print how much ddof=1 would change the result.
- Returns from prices: drop the first (NaN) return row, never set it to 0. A rolling 'mean of the previous N' needs N values: keep the default min_periods (never min_periods=1 unless the task says so).
- A reference time defined as 'the first quote at or after T' is reported as T (the time searched from); the quote's own timestamps go in their own fields. A snapshot of a table row (bucket_4) reports the row's values at the same point (after its fill).
<!-- /noindex -->
