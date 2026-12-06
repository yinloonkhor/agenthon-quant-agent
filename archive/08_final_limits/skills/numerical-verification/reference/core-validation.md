# Numerical notes (always applies)

- Follow the conventions the task states (compounding, day count, units per day or per year, signs) even if
  another convention seems better. Never mix two algebraic conventions in one formula. If the task defines helper
  quantities (forward values, discounted strikes, adjusted rates), use exactly those wherever the standard formula
  needs them, and test the formula against the other form.
- When the task fixes a numerical recipe (integration bounds, quadrature rule and number of nodes, solver
  tolerance, grid or step counts), use exactly that recipe: the reference used it, and a "better" setting
  changes the answer. Otherwise: checkers can demand very tight accuracy (relative 1e-6 or better) that the text
  never states. Never truncate an integral at a finite bound when the domain is infinite (pass `np.inf` to
  scipy.integrate.quad, or bound the neglected remainder). Use tight solver tolerances (1e-12 or better). Measure
  a numerical method's error against a closed form or a finer setting and refine until it is well below the
  tolerance.
- An interpolation or search grid must extend past the target (a CDF grid wider than the quantile you look up).
  Assert that the target lies strictly inside the range.
- Save floats at full precision; round only if the task says so. Do not write NaN or infinity into a saved file
  unless the task asks for missing values. For a degenerate case
  (empty table, zero degrees of freedom) write the explicit value the maths gives or the task states.
- Say the direction of every financial identity out loud before coding, and check it against your output. The
  currency with the higher interest rate trades at a forward discount (its forward price, in units of the other
  currency, is below spot). A higher volatility raises every vanilla option value. A longer maturity raises a call
  on a stock without dividends, but can lower a deep in-the-money put or a call on a dividend-paying stock. A large
  deviation from an identity in your own diagnostics is a bug in your code, not market data.
- Skew and kurtosis: if the task names scipy.stats.skew/kurtosis without arguments keep their defaults (bias=True,
  Fisher excess); pandas .skew()/.kurt() and scipy bias=False are the unbiased versions; kurtosis is excess
  unless stated. z-score, no ddof stated: ddof=0 with scipy.stats.zscore, np.std, sklearn StandardScaler; ddof=1 with
  pandas; print both if a tolerance is tight.
- If the task only says the feed has anomalies: audit it, drop NaN, blank and sentinel rows, check duplicate
  dates, count the valid rows and print every count.
- If the spec is ambiguous, choose the most standard reading, print the assumption, and check it with whatever
  consistency conditions the spec states.
- If a method is slow, make that method fast (vectorize, banded solvers; numba only if it imports) or use a coarser grid of the same
  method. Change method only under the method-choice rule.
- A requirement is something the task states. A check you invented yourself is not one: if it fails on a value
  that the mathematics makes legitimate (an exact 0 for a deep out-of-the-money option's gamma, a probability of
  exactly 1), the check is wrong, so fix the check. Never clamp, floor, round or otherwise edit computed values
  to satisfy a check you wrote. A clamp, floor or rounding the task prescribes is part of its method: apply it.
