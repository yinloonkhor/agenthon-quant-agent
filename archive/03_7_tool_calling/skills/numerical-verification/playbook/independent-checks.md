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
- Apply support or validity constraints only on the side where they bind.
- Report whether it converged. A fitted value equal to another estimator's value, or a constant penalty
  value, means a fallback ran.

Degenerate-output scan before saving: constant columns, a boundary stuck at one grid node, zero or NaN
blocks, identical numbers from two estimators, values outside natural ranges. Treat each hit as a suspect: if the
mathematics allows it (a deep out-of-the-money sensitivity that is exactly 0, a probability of exactly 1), it is
correct and your check is what to relax; otherwise it is a bug.

Type scan: load the saved file and check each field's type against the task text (booleans, integers, strings).

Pandas trap: a column named `T`, `size`, `count`, `index` or `values` collides with a DataFrame or Series
attribute (`row.T` is the transpose, not the column). Always read columns with `row["T"]`.

Time before scale: run a numerical method on one or two cases and time it, then extrapolate to the full set.
Vectorize across cases instead of looping in Python. If a command times out, the code is too slow: shrink the grid,
vectorize, or switch to an implicit or banded scheme. Do not rerun the same script unchanged.
