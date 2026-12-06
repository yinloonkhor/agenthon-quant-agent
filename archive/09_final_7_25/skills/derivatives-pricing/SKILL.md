---
name: derivatives-pricing
description: Option pricing and Greeks: closed forms, finite-difference PDEs, trees, Monte Carlo, implied volatility, put-call parity and implied forwards, barriers, Asian, digital, cliquet and other exotics, structured notes, jump-diffusion, FX options, hedging P&L. Use when a task prices options or other derivatives, computes Greeks or implied volatilities, audits option quotes, or validates a numerical pricer.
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
- digitals and barriers: cash_or_nothing, asset_or_nothing, barrier (vanilla payoff), binary_barrier (cash or asset
  payoff: a barrier digital), one_touch,
  discrete_barrier_shift (discrete against continuous monitoring)
- others: lookback_fixed, lookback_floating, baw_american, crr_binomial, geske_compound, kirk_spread, margrabe,
  forward_start, simple_chooser; FX deltas: helpers.fx.fx_delta; paths: helpers.processes.gbm_paths
If the task requires another method, the helper is the check, not the answer.

## 4. Check before saving
- Put-call parity C - P = S e^{-qT} - K e^{-rT}; prices inside their no-arbitrage bounds.
- Vanilla European only: delta in [0, 1] for a call and [-1, 0] for a put, gamma and vega >= 0 (barriers can
  have negative delta and gamma); knock-in + knock-out = vanilla only without rebate.
- Each reported Greek against a finite-difference bump of the saved price.
- A numerical method against the closed form on the European case, refined until the error is well below the
  tolerance.

## 5. Numerical methods in short
- PDE: build the operator once over all nodes (boundaries included) and use Crank-Nicolson with a banded solve;
  explicit stepping is unstable unless dt is tiny. American: apply the exercise constraint at every step as stated.
- Monte Carlo: discrete (e.g. daily) monitoring = continuous formula with the barrier moved away from spot,
  H exp(+0.5826 sigma sqrt(dt)) up, H exp(-0.5826 sigma sqrt(dt)) down (helpers.options.discrete_barrier_shift):
  compare like with like.
<!-- noindex -->
- Monte Carlo draws: reproduce the task's generator exactly (np.random.seed or RandomState and default_rng give
  different numbers), the shape and order of Z (paths x steps or steps x paths) and the antithetic pairing. Bumped
  Greeks reuse the same Z (common random numbers): draw Z once and pass that array to every bumped revaluation; a shared
  rng passed to each call draws new numbers (FD gamma off by 10x, put-call parity of Greeks fails). Report the standard
  error std / sqrt(n); with antithetics, std of the pair averages / sqrt(n_pairs).
- MC Greeks by FD, pathwise and LR for several payoffs fit in about 90 lines: one function maps the ONE Z to every
  discounted payoff, each bump is one call, each estimator is a per-path array x reported by
  `ve = lambda x: {'value': float(x.mean()), 'se': float(x.std(ddof=1) / np.sqrt(len(x)))}`:
  `def pay(S0=S0, sig=sig, T=T, r=r, Z=Z): S = gbm_paths(S0, r - q, sig, T / m, Z.T)[1:]; X = {'end': S[-1], 'avg': S.mean(0)}; return {key: np.exp(-r * T) * np.maximum(w * (X[u] - K), 0) for key, u, w in SPECS}, S`
  with SPECS = [(the task's key, 'end' or 'avg', +1 call / -1 put)]; `up, dn = pay(S0=S0 + h)[0], pay(S0=S0 - h)[0]`,
  FD delta `ve((up[k] - dn[k]) / (2 * h))` (sigma, r, T bumped the same way, the task's formulas as written).
  Pathwise, d = e^{-rT}, itm = w (X - K) > 0: delta `ve(w * d * itm * X / S0)` (a put's is negative); vega
  `ve(w * d * itm * dX)`, `dS = S * (np.log(S / S0) - (r - q + sig**2 / 2) * t[:, None]) / sig` (t the fixing times),
  dX = dS[-1] or dS.mean(0); rho `ve(w * d * itm * S[-1] * T - T * p)`, p the discounted payoff array. LR uses the
  terminal draw `Zt = (np.log(S[-1] / S0) - (r - q - sig**2 / 2) * T) / (sig * np.sqrt(T))` even for multi-step paths:
  delta `ve(p * Zt / (S0 * sig * np.sqrt(T)))`. Not available: {'value': None, 'se': None}. Convergence in N: pay(Z=Z[:N]).
- Discrete cash dividends: the escrowed model uses S - PV(dividends with ex-date in (t, T]) in place of S. In a
  PDE or lattice apply the jump V(S, t_d-) = V(S - D, t_d+) at each ex-date by interpolation on the grid (the stock drops
  by D). American: check early exercise just before each ex-date for calls and around it for puts.
<!-- /noindex -->

## 6. Common traps
- Theta: dV/dt = -dV/dT. A task-given bump formula is used as written (do not negate twice); otherwise negate a
  bump in time to maturity.
- Exact extreme values (delta 1.0, gamma 0) are correct: never clip or nudge them.
- Replacing a required scheme by a closed form, or filling outputs with stand-in values.

<!-- noindex -->
## 7. More methods (the task's definition wins)
- Crank-Nicolson with a kinked payoff oscillates: Rannacher start (2-4 fully implicit steps), strike on a node.
- American by PSOR, each time step: Gauss-Seidel sweeps V_j <- max(V_j + omega (y_j - V_j), payoff_j), y_j the
  Gauss-Seidel value, omega ~ 1.2-1.5, until max change < tol; warm start from the previous step. Vectorize
  where possible; for a put, projected Thomas (Brennan-Schwartz) is a fast direct alternative.
- Asian vs European (same K, T): the arithmetic Asian call is cheaper when r >= q; a put has no fixed order
  (with r > q the average sits below S_T and an Asian put can be worth more): compare numbers, do not assume.
- Asian, fixing dates t_i (i = 1..n; common variants: t_i = iT/n, or S_0 included): mu_i = ln S + (r - q -
  sigma^2/2) t_i, s_i^2 = sigma^2 t_i, mu = mean(mu_i), s_x^2 = (sigma^2/n^2) sum_ij min(t_i, t_j),
  s_xi = (sigma^2/n) sum_j min(t_i, t_j).
  Geometric: ln G ~ N(mu, s_x^2), call = e^{-rT}(e^{mu + s_x^2/2} N(d1) - K N(d1 - s_x)), d1 = (mu - ln K)/s_x + s_x.
  Arithmetic, Levy: M1 = (S/n) sum_i e^{(r-q) t_i}, M2 = (S^2/n^2) sum_ij e^{(r-q)(t_i+t_j) + sigma^2 min(t_i, t_j)},
  v = ln(M2/M1^2), call = e^{-rT}(M1 N(d1) - K N(d1 - sqrt(v))), d1 = (ln(M1/K) + v/2)/sqrt(v).
  Curran: K^ = 2K - (1/n) sum_i exp(mu_i + s_xi (ln K - mu)/s_x^2 + (s_i^2 - s_xi^2/s_x^2)/2),
  call = e^{-rT}((1/n) sum_i e^{mu_i + s_i^2/2} N((mu - ln K^)/s_x + s_xi/s_x) - K N((mu - ln K^)/s_x)).
  MC control variate: Y - b (X - geo_closed), X the geometric payoff, b = cov(Y, X)/var(X).
- Gap call (trigger K2, payoff S_T - K1): S e^{-qT} N(d1(K2)) - K1 e^{-rT} N(d2(K2))
  = asset_or_nothing(K2) - K1 cash_or_nothing(K2).
- Merton jumps (rate lam, ln jump ~ N(mu_J, delta^2)): k = e^{mu_J + delta^2/2} - 1, lam' = lam (1 + k);
  price = sum_n e^{-lam' T}(lam' T)^n/n! BS(S, K, T, r_n, sigma_n), sigma_n^2 = sigma^2 + n delta^2/T,
  r_n = r - lam k + n ln(1 + k)/T (q unchanged); stop when the Poisson tail is < 1e-12. A series the task writes out
  replaces this one.
- Implied-vol approximations (S' = S e^{-qT}, X = K e^{-rT}): Brenner-Subrahmanyam (ATM, S' = X)
  sigma ~ sqrt(2 pi/T) C/S'. Li ATM: a = sqrt(2 pi) C/S', z = cos(arccos(3a/sqrt(32))/3),
  sigma ~ (2 sqrt(2) z - sqrt(8z^2 - 6a/(sqrt(2) z)))/sqrt(T). Corrado-Miller: sigma sqrt(T) ~ sqrt(2 pi)/(S' + X)
  (C - (S' - X)/2 + sqrt(max((C - (S' - X)/2)^2 - (S' - X)^2/pi, 0))), accurate near the money, worse in the
  wings; print its RMSE against implied_vol. A variant the task gives wins. Li non-ATM and CMH variants: copy the
  task's formula and coefficients exactly; check each against implied_vol.
- Structured notes: fair value = zero-coupon N DF + option legs at the note's own terms: participation p on
  (N/S0) calls at the note's strike K (not S0 unless stated); a cap is a short call at the cap level (call spread);
  barrier protection or knock-out features are (N/S0) barrier options at the note's barrier (helpers.options.barrier,
  kind down_in/down_out/up_in/up_out). Issuer margin = issue price - fair value. Implied vol or breakeven: brentq
  on fv(sigma) - price over a bracket with a sign change; a capped or barrier note can be non-monotone in sigma
  (two roots), so scan a grid first. Check against Monte Carlo.
- Running maximum of X_t = mu t + sigma W_t, s = sigma sqrt(T): P(M_T <= m) = N((m - mu T)/s) - e^{2 mu m/sigma^2}
  N((-m - mu T)/s) (helpers.processes.bm_max_cdf; bm_min_cdf, first_passage_cdf, first_passage_pdf); joint, x <= m,
  m >= 0: P(X_T <= x, M_T <= m) = N((x - mu T)/s) - e^{2 mu m/sigma^2} N((x - 2m - mu T)/s). First passage to
  b > 0 with mu > 0: E[tau] = b/mu. A discretely monitored MC crosses less often (bias of order sqrt(dt)).
  MC hit test: up barrier path >= H, down barrier path <= L (a shared '>=' marks every path hit at t = 0); an MC probability of 1.0 is a direction bug.
<!-- /noindex -->

<!-- noindex -->
## Notes from my own past mistakes
- Hedge book: each share trade moves cash by -(shares x price) - fee, liquidation returns shares x price - fee, and the sold option brings in its premium (helpers.performance.cash_ledger).
- The day-0 hedge purchase pays its fee from cash and into the fee total like every trade (else P&L or cost is off by one constant at every frequency).
- X = ln S already drifts at mu = r - q - sigma^2/2: step X by mu dt (gbm_paths takes r - q); never subtract sigma^2/2 twice.
- Use the method the task names (Crank-Nicolson with PSOR stays CN, not a tree).
- Cash dividend: V(S, t_d-) = V(max(S - D, 0), t_d+), then the early-exercise max for an American; a put with dividends is worth more than without, a call less.
- Exercise boundary: search only where payoff > 0 (S <= K for a put) (helpers.options.fd_crank_nicolson, exercise_boundary).
- PSOR loops: Python floats in lists, not numpy scalars; time one pricing before the full run.
- Barriers and their bumped Greeks: helpers.options.barrier (vanilla payoff) or binary_barrier (digital), not a hand-typed reflection formula; knock-out = 0 past the barrier, in + out = vanilla.
- Forward-start ATM call = S0 e^{-q t_start} BS(S=1, K=1, t_end - t_start): the stock leg carries q, the strike leg is discounted at r.
  That BS keeps q (bs_price(1, 1, tau, r, sigma, q=q)). Check: the t_start = 0 period equals bs_price(S0, S0, tau, r, sigma, q=q) exactly.
- Reuse bs_price rather than retyping d1 (an extra 0.5 sigma sqrt(tau) double counts the variance).
- OU with jumps: jumps mean-revert too: mean + lam mu_J / kappa (1 - exp(-kappa tau)), variance + lam (mu_J^2 + sigma_J^2) / (2 kappa) (1 - exp(-2 kappa tau)), never lam tau ...; stationary variance (sigma^2 + lam (mu_J^2 + sigma_J^2)) / (2 kappa) (helpers.processes.ou_moments).
- An analytic result and its Monte Carlo check more than about 10% apart: one is wrong; fix it before saving.
  Tighter: more than 3 SE and 5% apart, or an MC-validation flag you compute coming out False, is a bug, not noise.
- A Monte Carlo price is e^{-rT} mean(payoff), SE e^{-rT} std(payoff, ddof=1) / sqrt(n), even when the task only says "average the payoffs"; an MC / closed-form ratio near e^{rT} means the discount is missing.
- Kirk spread call on F1 - F2 - K: b = F2 / (F2 + K), sigma_K = sqrt(s1^2 - 2 rho s1 s2 b + s2^2 b^2), Black on F1 against F2 + K (helpers.options.kirk_spread with F_i = S_i e^{(r - q_i)T}); the Margrabe vol (b = 1) is right only at K = 0.
- Closed-form approximations (Brenner-Subrahmanyam, Li, Corrado-Miller) use the task's discounted spot and strike (S~, K~) when it defines them, not the raw S and K.
- Note decomposition: n_options = participation x N / S0 (units of the underlying, never p x N); option value = n_options x unit price; note delta = n_options x unit delta (the option delta field is the unit delta); markup % = (price - fair value) / fair value x 100 unless stated. Position VaR with a fitted vol model: delta-normal z |note delta| S0 sigma_daily.
- Hedge P&L sanity: with daily rebalancing the final P&L is small next to the premium (costs and hedge error only); a P&L several times the premium, or one that jumps between frequencies, means a share trade changed the position without moving cash.
- Cliquet or forward-start by hand: S0 e^{-q t_start} bs_price(1, 1, t_end - t_start, r, sigma, q=q): q in both places (q=0 inside overprices every period); or helpers.options.forward_start.
- Times between timestamps (quote time to expiry time) in ACT/365: elapsed seconds / (365 x 86400), hours included, not whole calendar days, unless the task says dates; report in years.
  helpers.fixed_income.year_fraction(t0, t1, "ACT/365", intraday=True) does this (its default drops the hours); write (t1 - t0).total_seconds() / (365 * 86400), never delta.days + delta.seconds / 86400 / 365 (precedence bug).
- A 'GARCH vol' that feeds a pricer or VaR with no definition: the current conditional vol, sqrt(252 x sigma2_T) of the last fitted day (arch: conditional_volatility[-1] x sqrt(252)), not the long-run sqrt(252 omega / (1 - alpha - beta)) and not a daily figure; print all three.
- Relative bump (sigma, kappa +-1%): central difference divides by the absolute change, (P(p(1+h)) - P(p(1-h))) / (2 h p),
  never by 2h; echo the bump as the fraction used (0.01). Fit GARCH as arch_model(100 * r, mean='Zero') unless stated.
- A Black-Scholes benchmark for a jump model uses the vol the task names (e.g. total sigma_tot^2 = sigma^2 + lam (mu_J^2 + delta^2)), not the diffusion sigma; compute it before the comparison step.
- Outputs with both an 'expected payoff' and a 'price' (burn analysis, Monte Carlo): expected payoff = mean UNdiscounted payoff, price = discount factor x it; never the discounted mean under both names.
- Compound parity pairs options on the SAME inner option: call_on_call - put_on_call = BS call(S, K_inner, T_inner) - K_outer e^{-r T_outer} (geske_compound kind='put_on_call'; put_on_put pairs with call_on_put). Chooser: helpers.options.simple_chooser.
- A 'Monte Carlo validates / agrees' flag with no stated tolerance: |closed form - MC| <= 3 x MC standard error (at the stated path count), not a fixed absolute cut that passes or fails by draw luck.
<!-- /noindex -->
