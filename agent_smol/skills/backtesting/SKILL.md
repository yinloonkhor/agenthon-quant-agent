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
- The first and last dates and the number of periods match the task's rule. A date_range beside num_trading_days
  spans the price rows: start = the first price date (`dates.iloc[0]`), not the first return date; only
  return-named fields (in_sample_start) start a day later.
- Recompute one period by hand in a few lines (its signal, ranks, weights and return) and compare.
- Weights sum as stated at the step where the task states it; bucket sizes look right.
- Magnitudes: an annual Sharpe ratio above about 3, or a monthly return above about 50%, suggests a bug unless the
  data are synthetic. A Sharpe from daily data near 0.03 is still daily: "annualised" means x sqrt(252).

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
- Annualized return undefined: print mean * periods and CAGR; save the one the wording implies and say which. Trend / EMA-crossover signal undefined: sign(EMA_fast - EMA_slow) (+1/-1), 0 while either is NaN; never the raw EMA difference as a position size.
- Vol targeting: weight = target / vol in the same units: an annual target (0.10-0.20) divides the ANNUALIZED
  vol sqrt(252 sigma2_t); a daily vol gives ~16x the weight and pins every asset at its leverage cap.
- Compound returns for total return and drawdown (prod(1 + r) - 1), never a sum of simple returns. Regressions:
  helpers.regression.ols, or check lstsq coefficient order (intercept first) and that R^2 is in [0, 1].
- A target day absent from the data (an order day, a forecast day): build its bars from a time grid
  (helpers.data.session_grid), not from data rows. Word-list sentiment with no stated formula: use
  helpers.data.lexicon_score(text, pos, neg) (net whole-word count, unnormalised; never `w in text` substrings). Never write
  your own scorer; call it exactly: `from helpers.data import lexicon_score; df['score'] = df['text'].map(lambda s:
  lexicon_score(s, pos_words, neg_words))`, then apply any stated multiplier.
- Panels (id, date): one pass `for d, g in df.groupby('date', sort=True): P[d] = dict(ids=g[id].to_numpy(np.int64),
  Z=..., beta=..., ret=...)` (numpy per date; never df[df.date == t] in a loop, never .loc ids on a
  row-number index); cast ids to the stated type (int) before sorting, merging or tie-breaks
  (helpers.performance.ema).
- Rebalancing: weights set at t earn the return of t+1 and drift until the next rebalance (a return column that is
  already forward-looking is not shifted again); costs only on rebalance dates. Turnover: the task's definition
  wins; common variants: sum |dw| or sum |dw| / 2 (helpers.performance.turnover with halve).
- Factor-neutral weights with a turnover cap (a whole monthly residualize/forecast/legs/cap pipeline is ~70 lines,
  runs in ~6 s; an 800-line commented script is cut 5 times and saves nothing): weights are pd.Series on
  `ids = pd.Index(sorted(set(prev.index) | set(cur_ids))); wp = prev.reindex(ids, fill_value=0.0)`;
  `def proj(w, b): X = np.c_[np.ones(len(w)), b]; return w - X @ (np.linalg.pinv(X) @ w)` with b the input
  column as read (not its winsorized copy); cap: `wm = wp + cap / to * (wt - wp); nz = wm.index[wm != 0];
  wr = pd.Series(0.0, index=ids); wr[nz] = proj(wm[nz].to_numpy(), beta[nz]); wr /= wr.abs().sum()` (all held
  names, not only this month's legs), then the final shrink; report turnover = 0.5 * (wf - wp).abs().sum() (<= cap,
  cost = rate * 2 * turnover), never the pre-cap value; `prev = wf[wf != 0]`.
- GARCH in a backtest (the task's mean model and scaling win): res = arch_model(100*r, mean='Constant',
  vol='GARCH', p=1, q=1).fit(disp='off'); sigma_t = res.conditional_volatility / 100, omega / 1e4; cross-check
  helpers.garch.garch11_fit(r, 'constant', 'backcast') (same parameters and sigma path to about 1e-4).
  'Constant' only when the task states a mean term; no mean model stated: mean='Zero' (garch11_fit(r, 'zero', ...)).

## 7. Cash ledger and ordering
- Hedging or cash-constrained simulations: each period, accrue interest on the cash balance first, then add income
  and dividends, then do the trades with their fees, and settle everything at the terminal date (unless the task
  gives another order). Print the ledger for the first two periods and check cash + positions = equity.
- Ranks and sorts: the task's rule wins. Use a stable sort with an explicit tie-break (sort_values on [key, id],
  id ascending); a rank column in a sorted output table is then the position 1..N; rank(method="min",
  ascending=False) only when the task says ties share a rank. Print any ties near a bucket or top-N cut.
  "Deterministic" K-quantile sort with no stated formula (not qcut): `r = np.empty(n, int); r[np.lexsort((ids, x))] =
  np.arange(n); q = np.minimum(K, K * r // n + 1)` (0-based rank, ties by id ascending; q == 1 lowest).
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
  (wp - wb)(Rp_i - Rb_i); the three sum to Rp - Rb: in the loop store `alloc[i] = a_m` (a whole-array
  `alloc += a` adds a to every month), then `assert abs(alloc[i] + sel[i] + inter[i] - (Rp - Rb)) < 1e-10`. BHB uses Rb_i in allocation (same total). Linking
  over periods: the task's method (arithmetic sum, Carino or geometric).
  Rp = sum wp_i Rp_i + w_cash R_cash uses the instruments the portfolio holds (a substituted fund's own return),
  Rb the benchmark's. Drift between rebalances: w_i (1 + r_i) / sum_j w_j (1 + r_j), cash in both sums; start-of-
  period weights sum to 1 every period. Weight tables: pd.DataFrame(0.0, index, columns) (no dtype = object).
  Month m's return drifts weights into m+1, never into m's own start weights (look-ahead): `for m in months:` then
  `w = dict(target) if m in rebal_months else w; attribute(m, w); g = {k: w[k] * (1 + r[m][k]) for k in w}; w = {k: v / sum(g.values()) for k, v in g.items()}`.
  Carry w in that loop variable, never a dict of end weights keyed by date (a Timestamp key read back with a Period
  never matches, and .get(key, target) silently gives target weights every month); print a non-rebalance month's w.
  A monthly series from another file (cash rate) joins a month-end index on the same key type, never NaN-filled:
  `c.index = pd.to_datetime(c[date_col]) + pd.offsets.MonthEnd(0); r[name] = c[rate_col].reindex(r.index) / 12; assert r[name].notna().all()`
  (a Period index against Timestamps gives all NaN, and fillna(0) hides it).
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
- "The previous W rows" by position: X[t-W:t] or df.iloc[t-W:t]; df.loc[t-W:t] includes label t (W + 1 rows, row t's forward target leaks). Assert len(train) == W, transform row t (not t-1), and apply a PCA sign flip once (loadings or scores, not both).
- Timing: a signal from returns up to t-1 trades at t and earns day t's return; weights set at the close of t earn from t+1; hold weights between rebalances; never lag twice (a forward-looking target is compared at the same t). Check the indices on a length-10 example.
- Use each side's own columns (bid inputs for bids, ask for asks) unless the task says to share them.
- Compute cumulative columns after the final ascending-time sort; after an integer allocation assert the total and no negatives.
- Evaluate every candidate model on the same windows (one pure function per model).
- Burn-in: the Nth month is the Nth distinct date of the raw panel, indexed before any filtering.
- Never round CSV numbers (no float_format). Key per-asset values by asset name; never pair lists by position.
- Follow stated definitions, counts, cleaning order and formulas literally (same grouping, no extra filter or factor); an explicit sizing sentence beats a params cap.
- Clean first, then cut to the 'most recent N'; metrics and event counts cover only days with a full signal window, never warm-up rows; a last row with no forward return is not a rebalance.
- An exit at t fills at t+1: skip entries that day; no overlapping positions, no SELL before a BUY, no SELL and BUY on one date. trade_num starts at 1.
- A trades file with a type column (BUY/SELL) gets one row per fill: append a SELL row at each exit (forced close too) carrying the pnl, never back-fill pnl onto the BUY row; print the BUY and SELL counts. A daily file has one row per trading day (no extra initial-capital row on day 1's date).
- Next-open fills: keep a pending order; at the top of day t+1 fill it at the open, then value the book, then check signals with the post-fill position. Never change cash or shares on the signal day (an exit day then also signals an entry: extra trades).
- Sizing and Kelly simulations: the portfolio return is f r (plus fees the task names); add no cash leg at rf and subtract no risk-free rate unless the task says so.
- Z-scoring before PCA or another scikit-learn-style step with no ddof given: use ddof=0 (StandardScaler), state it, and print how much ddof=1 would change the result.
- Returns from prices: drop the first (NaN) return row, never set it to 0. A rolling 'mean of the previous N' needs N values: keep the default min_periods (never min_periods=1 unless the task says so) and never fillna(0) its warm-up: those days get no signal, rank, IC or position. An item the task says to skip that day is NaN, not 0.
- A weight built from data through day t (EMA of price_t, EWMA vol including r_t) earns r_{t+1}: port_r[t] = sum w[t-1] r[t] when the task gives no timing rule (a timing rule the task states wins); never w[t] r[t] by default.
- A stated trade start day or 'during the trading period': every statistic (return, vol, Sharpe, drawdown, factor regression, hit rate) uses only the rows from the trade start on; print the length of the series you summarise.
- Per-level order flow (limit, cancel, market order notionals by level i): build level i from level i's own columns on each side; never substitute an aggregate trade column (total buys or sells) repeated at every level.
- A reference time defined as 'the first quote at or after T' is reported as T (the time searched from); the quote's own timestamps go in their own fields. A snapshot of a table row (bucket_4) reports the row's values at the same point (after its fill).
- Long/short book from selections: long weights > 0, short weights < 0 (short gross 0.5 means the shorts sum to -0.5; net = sum of signed weights) unless the task says weights are unsigned.
- A row with no usable model (insufficient history, null expected return) gets sign 0 and conviction/signal 0.0, never NaN: a NaN signal drops it from ranks 1..N and from the long/short cut; assert each date's ranks are exactly 1..N.
- A comparison signal (fast > slow, score > 0) while an input is still NaN (EMA seed, vol warm-up) gives position 0: np.where(fast > slow, 1, -1) silently turns NaN into -1, so mask NaN first.
- Periodic rebalancing (monthly) with a stated trade start day: the first positions open on the trade start day (count it as a rebalance), then rebalance on each scheduled date; never stay flat until the first month start.
- first_/last_ fill fields (quote time, id, price): from the first/last row with fill_qty > 0, never row 0 or -1 (often an empty bucket) or a 0 default.
- Wide return panels: dates as the index (set_index('date')) so every column is an asset; a date column left in a returns frame breaks corrcoef/OLS (DTypePromotionError). Leader/lagger fields hold asset names, never the formula's A/B.
  A signed pair statistic keeps its sign when the names swap: `asym = c_ab - c_ba; leader, lagger = (a, b) if asym >= 0 else (b, a)`
  (never asym = -asym or abs(asym) there; abs only as the sort key).
  Residual (market-model) panels: `resid = pd.DataFrame({c: r[c] - (alpha[c] + beta[c] * r[mkt]) for c in non_mkt})`, no market
  column, then slice every window from it (in-sample, out-of-sample, each subperiod) so every ranking is over the same pairs.
<!-- /noindex -->
