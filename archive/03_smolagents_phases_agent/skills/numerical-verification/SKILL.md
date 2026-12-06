---
name: numerical-verification
description: Independent cross-checks, tolerance discipline, optimizer checks and degenerate-output detection
always: true
---
### Check every core number independently
- Pick at least one check that does not reuse the code under test: a closed form, a textbook or limiting case, an
  identity or no-arbitrage relation (parity, bounds, parts summing to a total), a second method or a finer grid,
  repricing the inputs with the fitted result, a finite-difference bump of a reported sensitivity, a magnitude check.
- Say the direction of every financial identity before coding and check it on your output. The higher-rate currency
  trades at a forward discount: before saving a forward, check that it moved from spot in that direction (forwards
  built with the two rates swapped were the most common FX error). Higher volatility raises every vanilla option
  value. A large deviation from an identity in your own diagnostics is a bug in your code, not in the data.

### Numerical recipe and accuracy
- If the task fixes a recipe (integration bounds, quadrature rule and nodes, tolerances, grid or step counts), use
  exactly that recipe. Otherwise checkers may demand relative accuracy of 1e-6 or better: integrate infinite domains
  to infinity (pass np.inf to scipy.integrate.quad), use solver tolerances of 1e-12, and refine a numerical method
  until its error against a closed form or a finer setting is well below the tolerance.
- A search or interpolation grid must extend past the target; assert that the target lies strictly inside it.
- Read distribution names literally: a "standard" or "standardized" Student-t means location 0 and scale 1, as
  scipy's stats.t(df) and numpy's standard_t give it; rescale to unit variance only when the task says so. Print one
  true quantile next to its library value (for example stats.t.ppf(0.99, df)) to confirm the reading.
- If the task names a numerical scheme without its formula, write the update for one node in one function, test it
  on cases with known answers (a constant, a linear function, a closed-form limit), and watch the error shrink as you
  refine before scaling up.

### Fits, degenerate outputs and edge cases
- Evaluate an objective at a known-valid point before optimizing, and report whether the optimizer converged. A fitted
  value equal to its start, or to another estimator's value, means a fallback ran.
- Before saving, scan for constant columns, zero or NaN blocks, identical numbers from two methods and values stuck at
  a grid edge. If the mathematics allows the value (an exact 0 gamma deep out of the money), keep it.
- Never write NaN or infinity unless the task asks for missing values; for a degenerate case write the value the
  mathematics gives or the task states.
- Never clamp, floor, round or edit computed values to pass a check you wrote; a clamp or floor the task prescribes
  is part of its method.
- If the spec is ambiguous, choose the most standard reading, print the assumption, and test it against any
  consistency condition the task states.

### When something fails or is slow
- Read the whole error, state its root cause in one # comment before changing code, and fix every occurrence of the
  same pattern at once. If the same error returns, re-read the data (columns, dtypes, units, shapes).
- Time a numerical method on one or two cases before the full run; vectorize; if it is too slow, use a coarser grid
  of the same method rather than another method.
