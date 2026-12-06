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
- Spot or price at date D: the last close on or before D (last row <= D), even if the file runs further.
- A date-only end bound includes that whole day: timestamps < end + 1 day (<= end drops intraday rows on it).
- np.where(a > b, x, y) puts NaN comparisons (warm-up rows) in y: mask them explicitly (0 or NaN as the task says).
- Mixed date formats: parse each value against an explicit format list (%Y-%m-%d, %m/%d/%Y, %d-%b-%y) and assert
  no NaT (no silent inference).
