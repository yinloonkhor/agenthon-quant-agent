keywords: *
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
  clip or perturb correct values, and never rewrite a correct computation to avoid them.
- Greek units follow the task: vega per 1.0 of volatility vs per 1 percentage point; theta per
  year vs per calendar day. Convert exactly as stated.
- Theta is the sensitivity to the passage of time, dV/dt = -dV/dT (T is the time to maturity), and is usually
  negative for a long option. The textbook Black-Scholes theta formula already is dV/dt. If you get theta from a
  bump in T, negate the difference. Give your own theta check the same units as the output (per year or per
  calendar day): a units mismatch looks like a sign or accuracy error.
- Implied volatility: Newton with a bisection fallback inside bounds; verify by repricing.
- PDE or lattice: refine grid or steps and compare with a closed form where one exists; the error
  must be well below any stated tolerance. Whether the closed form is the check or the answer follows
  the method-choice rule in spec-compliance.
- Monte Carlo: fix the seed, use antithetic variates, report standard error, and compare with a
  closed form or a lattice.
- Path-dependent and barrier options: check limiting cases (barrier far away gives vanilla;
  knock-in plus knock-out equals vanilla).
