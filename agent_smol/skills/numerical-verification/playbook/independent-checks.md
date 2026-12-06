# Independent checks

Pick at least one check per core computation that does not reuse the code under test:
- a closed form, a textbook special case, or a limiting case (a parameter goes to 0 or infinity);
- an identity or no-arbitrage relation (parity, bounds, budget or accounting identities, symmetries);
- a second implementation with a different algorithm or a refined grid (compare, then refine until the
  difference is far below any tolerance);
- repricing the inputs with the fitted or bootstrapped result;
- a bump test: finite-difference a reported sensitivity and compare;
- a plausibility check of magnitude and units (does a cross rate, volatility or price look like a real value?).

Convergence of a solver only shows it inverts its own inputs. It says nothing about whether the inputs are right.

Optimizers and fits:
- Evaluate the objective at a known-valid parameter point before optimizing.
- Bound a parameter only on the side the model needs (a variance needs a floor at 0, not a ceiling).
- Report whether it converged. A fit equal to its start or to another estimator's value, or a constant penalty
  value, means a fallback ran or the optimizer never moved. A parameter on a bound is suspect: check it (GARCH alpha = 0 or a zero weight
  can be legitimate).

Maximum likelihood fits:
- Evaluate the negative log-likelihood at a known-valid point first, then run seeded multi-starts (for example
  L-BFGS-B with bounds) and keep the best log-likelihood.
- AIC = 2k - 2LL and BIC = k ln(n) - 2LL, with k counted per model family (every fitted mean, scale, shape, df).
- Standard errors: square roots of the diagonal of the inverse observed information (the Hessian of the negative
  log-likelihood at the optimum).

Degenerate-output scan before saving: constant columns, a boundary stuck at one grid node, zero or NaN
blocks, identical numbers from two estimators, values outside natural ranges. Treat each hit as a suspect: if the
mathematics allows it (a deep out-of-the-money sensitivity that is exactly 0, a probability of exactly 1), it is
correct and your check is what to relax; otherwise it is a bug.

Type scan: load the saved file and check each field's type against the task text (booleans, integers, strings).

Pandas trap: a column named `T`, `size`, `count`, `index` or `values` collides with a DataFrame or Series
attribute (`row.T` is the transpose, not the column). Always read columns with `row["T"]`.
Pandas `resample()` creates a row for every empty bin (nights, weekends, holidays) with volume summing to 0, not NaN,
so `dropna` keeps them: drop empty bins (helpers.data.resample_ohlcv with drop_empty=True, or groupby on
`dt.floor(freq)`) and count bars per day before applying a complete-day rule.

Per-group work (winsorize, z-score, rank per date or per sector): use groupby(...).transform or quantiles computed once per group with a vectorized clip, never a Python loop over groups x columns.

One computation, one function: a forecast or weighting used in a backtest and again for the final output comes from
the same function, never re-coded (a reversed lag order is a silent error). Integer allocation: use
helpers.data.largest_remainder on arrays in output order, and sort rows by time before writing.

Time before scale: run a numerical method on one or two cases and time it, then extrapolate to the full set.
Vectorize across cases instead of looping in Python. If a command times out, the code is too slow: shrink the grid,
vectorize, or switch to an implicit or banded scheme. Do not rerun the same script unchanged.
