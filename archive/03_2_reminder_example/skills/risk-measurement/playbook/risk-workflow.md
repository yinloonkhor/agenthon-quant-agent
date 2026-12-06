# Risk workflow
1. Sampling: follow the stated procedure and seed exactly (the same random primitives, in the same order).
   Equivalent but different generators change the seeded results.
2. Implement each named estimator as itself. Two different estimators returning identical numbers means a
   stand-in.
3. True or reference values: use closed forms. Where the task prescribes a numerical recipe (integration
   bounds, quadrature nodes, tolerances), use exactly that; otherwise integrate tails to infinity or bound the
   remainder, with tight tolerances.
4. Maximum-likelihood fits: evaluate the likelihood at a known-valid point first. Estimate exactly the
   parameters the task names, by the procedure it names, and hold fixed what it fixes: a GPD fitted to
   excesses over a threshold has location 0 (scipy.stats.genpareto.fit(excesses, floc=0)); a copula
   correlation obtained by inverting Kendall's tau stays fixed while the degrees of freedom are found by profile
   likelihood. Only when the task leaves the parametrization open, fit all parameters of the named distribution
   jointly (a location-scale model has a location, a scale and a shape) rather than fixing location or scale at
   the sample mean or standard deviation. A Student-t scale is not the standard deviation (the standard
   deviation is scale * sqrt(df / (df - 2))). Small-valued data (returns near 0.01) can stall gradient
   optimizers: fit log-scale and log-df parameters, or give better starting values; rescale the data (for
   example x 100) only if the task does not forbid it, and convert every parameter back to the original units.
   Always print `success` and the fitted values next to the starting values: a result equal to the start (for
   example df exactly at its initial guess) did not converge. If the task names a fitting routine or library
   (t.fit, genpareto.fit, arch_model), report its result as it is. Only if it names none, fit again with a
   derivative-free method (Nelder-Mead) on the same objective and keep the result with the higher log-likelihood. Compute standard errors the way the task names (for example from the numerical Hessian of
   the log-likelihood).
   GARCH-type models: omega and the long-run variance are in squared units of the series you fitted (decimal
   squared for decimal returns). The arch package fits decimal returns as given (it only prints a
   DataScaleWarning); with arch_model(..., rescale=True), or data you multiplied by 100 yourself, omega is in
   percent squared and must be divided by 100^2 (res.scale says which). arch starts the variance recursion from
   its own backcast: if the task states a start value (sample variance, first squared return), pass it
   (fit(backcast=...)) or write the recursion yourself.
5. Counting tasks (transitions, defaults, exposures): reconcile totals with the source tables, apply any
   corrections at the finest level before aggregating, and use exactly the named count columns.
6. Checks: ES at least VaR, VaR increasing with confidence, exceedance counts near the expected number,
   parameter bounds, rows of transition matrices summing to one.
