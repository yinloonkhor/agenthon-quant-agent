# Derivatives pricing notes

- European call with dividend yield q: d1 = (ln(S/K) + (r - q + sigma^2/2) T) / (sigma sqrt(T)),
  d2 = d1 - sigma sqrt(T), price = S e^{-qT} N(d1) - K e^{-rT} N(d2). If the task defines forward
  S~ = S e^{-qT} and K~ = K e^{-rT}, the equivalent form is d1 = ln(S~/K~) / (sigma sqrt(T)) + sigma sqrt(T)/2.
  Do not add the (r - q) T drift on top of ln(S~/K~).
- Checks: put-call parity C - P = S e^{-qT} - K e^{-rT}; call in [max(0, S~ - K~), S~]; put in
  [max(0, K~ - S~), K~]; delta in [0,1] for a call and [-1,0] for a put; gamma and vega non-negative.
- Exact values at the extremes are correct, not violations: a delta of exactly 1.0, 0.0 or -1.0 and a gamma or vega
  of exactly 0 (or about 1e-200) appear when an option is far in or far out of the money. A task that says a
  quantity lies in an open interval states a mathematical fact, not an instruction to nudge values. Never floor,
  clip or perturb correct values, and never rewrite a correct computation to avoid them. A floor or clip the
  task itself prescribes (for example "floor the local variance at 1e-10", "set it to NaN when ...") is part
  of the method: apply exactly that one.
- Greek units follow the task: vega per 1.0 of volatility vs per 1 percentage point; theta per
  year vs per calendar day. When the task gives a finite-difference formula, its formula fixes the unit, even
  if a label says otherwise (a bump of 0.01 in sigma divided by 0.01 is per 1.0 of volatility).
- Theta: if the task gives its own formula or sign (for example -(V(T - h) - V(T)) / h), compute exactly that
  in the task's units, even where it differs from the textbook. Otherwise theta is the sensitivity to the
  passage of time, dV/dt = -dV/dT (T is the time to maturity), usually negative for a long option; the textbook
  Black-Scholes theta formula already is dV/dt, so a bump in T must be negated. Give your own theta check the
  same units as the output (per year or per calendar day): a units mismatch looks like a sign or accuracy error.
- Implied volatility: use the solver the task names exactly (start value, iteration, stopping rule, bounds).
  If it names none, Newton with a bisection fallback inside bounds. Verify by repricing.
- PDE or lattice: refine grid or steps and compare with a closed form where one exists; the error
  must be well below any stated tolerance. Whether the closed form is the check or the answer follows
  the method-choice rule in spec-compliance.
- Monte Carlo: reproduce the task's sampling recipe exactly: generator and seed call, order of draws, number
  of paths and steps, plain or antithetic, and its standard-error formula (often std(payoffs, ddof=1) /
  sqrt(n_paths)). Antithetic or other variance reduction changes every seeded number, so add it only when the
  task asks for it or leaves the sampling free. Compare with a closed form or a lattice.
- Monitoring: closed forms for barriers and lookbacks assume continuous monitoring. A daily-stepped simulation
  differs systematically, by about 0.5826 * sigma * sqrt(dt) on the barrier or extreme (Broadie, Glasserman
  and Kou). Compare like with like: price the closed form at the shifted barrier
  (helpers.options.discrete_barrier_shift) or report the gap as it is. Never tune the simulation or set a
  validation flag by hand to make them agree.
- Path-dependent and barrier options: check limiting cases (barrier far away gives vanilla;
  knock-in plus knock-out equals vanilla).
- FX options: Garman-Kohlhagen, the foreign rate playing the dividend yield; a pair XXX/YYY quotes units of YYY per
  1 XXX. Use the task's delta convention (spot, forward, premium-adjusted: helpers.fx.fx_delta and
  fx_strike_from_delta), convert money-market rates and day counts to the rates the formula needs, and reproduce
  one quoted example per convention before using it.
