---
name: numerical-verification
description: Independent cross-checks, tolerance discipline, optimizer checks and degenerate-output detection
always: true
---
# Numerical verification (always applies)

- Cross-check each core computation with something that does not reuse it (see the independent checks below).
- Unless the task fixes the numerical recipe, checkers may demand very tight accuracy that the text never states:
  see the numerical notes below.
- Look for degenerate outputs before saving: constants across time or rows, all zeros, identical results
  from different methods, values stuck at a grid edge.
- After any optimizer or root finder, confirm it converged and did not fall into a penalty or fallback branch.
  An infeasible branch of an objective returns a large finite penalty (1e10 when minimised), never np.inf or nan.
- Speed (a run stops at 120 s): print each heavy step's seconds; X = df.to_numpy() once, never df.iloc / .apply /
  iterrows inside a loop or an optimizer objective; vectorise over paths, options and dates; no float matrix above
  ~1e7 cells (simulate in row chunks, keep the small result). Variables under 12 MB survive an append; the work
  folder is a 64 MB in-memory disk, so never np.save a large array there.
- Per-period panel loops (hundreds of dates; pandas per period cost 60 s, numpy 3 s): `for d, g in df.groupby('date', sort=True):`
  `A = g[cols].to_numpy(float); lo, hi = np.nanpercentile(A, [1, 99], axis=0); A = np.clip(A, lo, hi)`; all regressions on one
  X at once: `R = Y - X @ (np.linalg.pinv(X) @ Y)`. Never df[df.date == d], g[col] = ... per column, or df[(df.id == i) & ...]
  per entity; align by id: `w_prev = pd.Series(prev).reindex(ids, fill_value=0.0).to_numpy()`.
- Monte Carlo with n_sims x n_names >= 1e7: draw in row chunks (see the credit skill's chunked loop); keep bool/vector results only.
- Spot or price at date D: the last close on or before D (last row <= D), even if the file runs further.
- A date-only end bound includes that whole day: timestamps < end + 1 day (helpers.data.date_range_filter).
- Sort dated series oldest-first before diff, rolling or argmax; the date of a tied extreme is the earliest
  (helpers.data.argmax_earliest / argmin_earliest).
- np.where(a > b, x, y) puts NaN comparisons (warm-up rows) in y: mask them explicitly (0 or NaN as the task says).
- Parse dates once (helpers.data.parse_dates_once passes parsed values through and reports NaT counts).
- Mixed date formats: parse each value against an explicit format list (%Y-%m-%d, %m/%d/%Y, %d-%b-%y) and assert
  no NaT (no silent inference).
- A descriptive std of observed data (yearly totals, historical payoffs, a return sample) with no ddof stated:
  ddof=1 (sample std, pandas default); a ddof the task states for one estimator applies to its other sample stds.
- OLS slope / market-model beta with intercept: `beta, alpha = np.polyfit(x, y, 1)`; a hand-written
  cov / var must share ddof (np.mean((x - mx) * (y - my)) is ddof=0, np.var(x, ddof=1) is not).
- pandas: a column named T (or size, shape, values, index) is df['T']; df.T is the transpose, so df[df.T == x] filters
  nothing and a flag built on it is wrong. After read_csv(index_col=...) the key is the index: iloc[:, 1:] drops data.
- Counts: n_obs of a level series is counted before differencing; its changes or returns number n_obs - 1.
  A dataset date_range next to a trading-day count spans the price rows; only return-named fields start a day later.
  A num_observations inside a fit's block (beside its slope, R^2) counts the rows the fit used (n_obs - 1 for a lag regression).
- np.linalg.lstsq returns (beta, SSR, rank, sv): its 2nd output is already the sum of squared residuals; residuals are y - X @ beta.
- Pairs (x_t, x_{t+1}) within a group (same year, same ID): nxt = df.groupby(g)['x'].shift(-1), then dropna; a
  diff() != 0 mask tests t-1 vs t, so it drops the group's first pair and keeps the cross-boundary one.
- df.loc[a:b] includes label b: a W-row window by position with named columns is df[cols].iloc[t-W:t].
- Long panel (date, symbol, close): pivot to date x symbol before np.log(px).diff() or pct_change (or groupby(symbol)
  .shift); a plain shift on the stacked frame takes the previous row's other stock, and correlation signs go wrong.
