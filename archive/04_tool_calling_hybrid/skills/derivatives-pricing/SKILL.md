---
name: derivatives-pricing
description: Option pricing and Greeks: closed forms, finite-difference PDEs, trees, Monte Carlo, implied volatility, put-call parity and implied forwards, barriers and other exotics, FX options. Use when a task prices options or other derivatives, computes Greeks or implied volatilities, audits option quotes, or validates a numerical pricer.
---
# Derivatives pricing: the process

## 1. Pin down before coding (one # comment each, quoting the task)
- Contract: call or put, European or American, the payoff (cash or asset, gap, barrier in or out, rebate), and
  barrier monitoring (continuous or discrete).
- Inputs: rates and dividend or carry (continuous yield, forward form S e^{-qT} and K e^{-rT}), and time to
  maturity in the task's day count.
- Method: the one the task requires (closed form, PDE, tree, Monte Carlo, a named approximation), or free choice.
- Greek units and signs: vega per 1.0 or per 1 point of volatility, theta per year or per day and its sign; when
  the task gives a finite-difference formula, that formula fixes the unit.
- Monte Carlo: seed, draw order, paths, steps, antithetic or not, and the standard-error formula. Implied
  volatility: the solver, start value and tolerance.

## 2. Build in this order
1. A closed-form benchmark for the plain European case (Black-Scholes with q).
2. The required method, tested first on the European case against the benchmark.
3. Greeks as the task defines them, then the outputs.

## 3. Use the tested helpers (pass the conventions above as arguments)
- vanilla and Greeks: helpers.options.bs_price, bs_greeks, black76, implied_vol
- digitals and barriers: cash_or_nothing, asset_or_nothing, barrier, binary_barrier, one_touch,
  discrete_barrier_shift (discrete against continuous monitoring)
- others: lookback_fixed, lookback_floating, baw_american, crr_binomial, geske_compound, kirk_spread, margrabe,
  forward_start, simple_chooser; FX deltas: helpers.fx.fx_delta; paths: helpers.processes.gbm_paths
If the task requires another method, the helper is the check, not the answer.

## 4. Check before saving
- Put-call parity C - P = S e^{-qT} - K e^{-rT}; prices inside their no-arbitrage bounds.
- Delta in [0, 1] for a call and [-1, 0] for a put; gamma and vega >= 0; knock-in + knock-out = vanilla.
- Each reported Greek against a finite-difference bump of the saved price.
- A numerical method against the closed form on the European case, refined until the error is well below the
  tolerance.

## 5. Numerical methods in short
- PDE: build the operator once over all nodes (boundaries included) and use Crank-Nicolson with a banded solve;
  explicit stepping is unstable unless dt is tiny. American: apply the exercise constraint at every step as stated.
- Monte Carlo: daily monitoring differs from the continuous closed form by about 0.5826 sigma sqrt(dt) on the
  barrier: compare like with like.

## 6. Common traps
- Theta: dV/dt = -dV/dT; a bump in time to maturity must be negated.
- Exact extreme values (delta 1.0, gamma 0) are correct: never clip or nudge them.
- Replacing a required scheme by a closed form, or filling outputs with stand-in values.
