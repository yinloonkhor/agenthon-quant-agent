# Risk workflow
1. Sampling: follow the stated procedure and seed exactly (the same random primitives, in the same order).
   Equivalent but different generators change the seeded results.
2. Implement each named estimator as itself. Two different estimators returning identical numbers means a
   stand-in.
3. True or reference values: use closed forms; integrate tails to infinity or bound the remainder; use
   tight tolerances.
4. Maximum-likelihood fits: evaluate the likelihood at a known-valid point first. Fit ALL parameters of the
   named distribution jointly (a location-scale model has a location, a scale and a shape): never fix the
   location or scale at the sample mean or standard deviation and fit only the shape. A Student-t scale is
   not the standard deviation (the standard deviation is scale * sqrt(df / (df - 2))). Returns near 0.01 next
   to a degrees-of-freedom near 5 stall gradient optimizers: multiply the data by a constant (for example
   100), fit all parameters, and convert location and scale back, or fit log-scale and log-df. Always print `success` and the fitted values next to the starting
   values: a result equal to the start (for example df exactly at its initial guess) did not converge. Then
   fit again with a derivative-free method (Nelder-Mead) or the distribution's own `.fit` and keep the
   result with the higher log-likelihood. Compute standard errors the way the task names (for example from
   the numerical Hessian of the log-likelihood).
5. Counting tasks (transitions, defaults, exposures): reconcile totals with the source tables, apply any
   corrections at the finest level before aggregating, and use exactly the named count columns.
6. Checks: ES at least VaR, VaR increasing with confidence, exceedance counts near the expected number,
   parameter bounds, rows of transition matrices summing to one.
