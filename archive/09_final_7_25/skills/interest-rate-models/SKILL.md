---
name: interest-rate-models
description: Short-rate models: Vasicek, CIR and Hull-White bond prices, caps, floors and caplets (a cap or floor is a strip of caplets), swaptions (Jamshidian, Black and Bachelier formulas), trinomial trees, Bermudans, calibration, DV01. Use when a task simulates or fits a short rate, prices bonds or rate options in a short-rate or Black model, or calibrates one.
---
# Interest-rate models: the process

## 1. Pin down before coding (one # comment each, quoting the task)
- Dynamics: dr = a(b - r)dt + sigma dW (Vasicek), sigma sqrt(r) dW (CIR), dr = (theta(t) - a r)dt + sigma dW (HW).
- Initial curve: zero rates or discount factors, compounding, interpolation.
- Instruments: reset/pay dates, accrual tau, strike K, payer or receiver, exercise dates.
- Calibration: targets (prices or Black/normal vols), weights, bounds, start values; bump size.

## 2. Build in this order
1. P(0,t), f(0,t) = -d ln P(0,t)/dt (helpers.fixed_income.discount_factor, zero_rate).
2. Closed-form ZCB P(t,T), then bond options, then caps/swaptions.
3. Tree or Monte Carlo only where required (Bermudan), checked against step 2.
4. Calibration (least squares), then DV01 with parameters fixed, following the task's definition (bump size,
   direction, sign); common: (V(curve - 1bp) - V(curve + 1bp))/2, V(-1bp) - V(0), V(+1bp) - V(0).

## 3. Key formulas (tau = T - t, P = A exp(-B r), y = -ln P / tau)
- Vasicek: B = (1 - exp(-a tau))/a, ln A = (B - tau)(a^2 b - sigma^2/2)/a^2 - sigma^2 B^2/(4a);
  y(tau -> inf) = b - sigma^2/(2a^2). Fit/simulate: helpers.processes.ou_fit (its kappa, theta, sigma
  are Vasicek a, b, sigma), ou_paths_exact.
- CIR: g = sqrt(a^2 + 2 sigma^2), E = exp(g tau) - 1, D = (g + a)E + 2g; B = 2E/D,
  A = (2g exp((a + g)tau/2)/D)^(2ab/sigma^2); y(inf) = 2ab/(a + g). Feller: 2ab >= sigma^2.
- CIR transition (MLE): c = 2a/(sigma^2 (1 - exp(-a dt))); 2c r_{t+dt} ~ ncx2(df = 4ab/sigma^2,
  nc = 2c r_t exp(-a dt)); pdf(r') = 2c * scipy.stats.ncx2.pdf(2c r', df, nc).
- Hull-White code (tested): helpers.fixed_income.log_linear_curve, hw_bond, hw_bond_option, hw_caplet,
  hw_swaption_jamshidian, hw_tree, hw_tree_swaption (European and Bermudan, exercise boundary). Check
  hw_bond(c, a, s, 0, T, c.f(0)) == P(0,T) and sum(tree['Q'][m]) == P(0, m dt) before pricing.
- Hull-White: theta(t) = f_t(0,t) + a f(0,t) + sigma^2/(2a)(1 - exp(-2at)); B as Vasicek,
  P(t,T) = P(0,T)/P(0,t) exp(B f(0,t) - sigma^2/(4a)(1 - exp(-2at)) B^2 - B r(t)).
- Option at T on ZCB maturing S, strike X: sp = sigma/a (1 - exp(-a(S - T))) sqrt((1 - exp(-2aT))/(2a)),
  h = ln(P(0,S)/(X P(0,T)))/sp + sp/2; call = P(0,S)N(h) - X P(0,T)N(h - sp),
  put = X P(0,T)N(sp - h) - P(0,S)N(-h).
- Caplet (reset T, pay S) = (1 + K tau) put(X = 1/(1 + K tau)); floorlet uses the call.
- Jamshidian (expiry T, coupons c_i = K tau_i, +1 at the last date): solve r* with
  sum c_i P(T,t_i,r*) = 1, X_i = P(T,t_i,r*); payer = sum c_i put_i(X_i), receiver = sum c_i call_i.
- Trinomial tree on x (dx = -a x dt + sigma dW): node spacing h = sigma sqrt(3 dt), M = exp(-a dt) - 1,
  j_max = ceil(0.184/(a dt)); middle branching pu = 1/6 + (j^2M^2 + jM)/2, pm = 2/3 - j^2M^2,
  pd = 1/6 + (j^2M^2 - jM)/2; at +j_max branch to j, j-1, j-2: pu = 7/6 + (j^2M^2 + 3jM)/2,
  pm = -1/3 - j^2M^2 - 2jM, pd = 1/6 + (j^2M^2 + jM)/2 (mirror at -j_max). Forward induction with
  Arrow-Debreu Q (Q_0 = 1): alpha_m = (ln sum_j Q_{m,j} exp(-j h dt) - ln P(0,(m+1)dt))/dt, rate at node
  = alpha_m + j h, Q_{m+1,k} = sum_j Q_{m,j} p_jk exp(-(alpha_m + j h)dt). Bermudan: backward
  induction, V = max(continuation, exercise value) at each exercise date.

<!-- noindex -->
Market formulas (helpers.options.black76(F, K, T, sigma, discount, option)):
- Black caplet: black76(F, K, T_fix, sigma, discount = tau * P(0,T_pay)), F = (P(0,T_fix)/P(0,T_pay) - 1)/tau;
  floorlet with option="put".
- Payer swaption: black76(S_swap, K, T, sigma, discount = annuity), annuity = sum tau_i P(0,t_i); receiver "put".
- Normal (Bachelier), d = (F - K)/(sigma_n sqrt(T)): payer = annuity [(F - K)N(d) + sigma_n sqrt(T) n(d)],
  receiver = annuity [(K - F)N(-d) + sigma_n sqrt(T) n(d)].
- Curve values between nodes need an interpolation choice (task's, else state one) used consistently.
<!-- /noindex -->

## 4. Checks before saving
- HW P(0,T) reprices the input curve; sum_j Q_{m,j} = P(0, m dt) in the tree.
- Vasicek/CIR ZCB against Monte Carlo within a few standard errors.
- ATM payer = receiver; tree European swaption = Jamshidian to ~0.1%; Bermudan >= European.
- A co-terminal Bermudan's first exercise date is the expiry T0 itself: count exercise dates against the task's list.
  exercise_times = [T0] + pay_times[:-1]; pay_times start at T0 + delta, so pay_times[:-1] alone drops T0.

## 5. Common traps
- Parameter order (a, b, sigma) and sigma vs sigma^2; ncx2 used on r instead of 2c r (missing Jacobian 2c).
- A tree whose alpha is not fitted step by step.
- Exercise value = value of the remaining swap/bond after the exercise date, excluding cash flows paid on or
  before it.
- Fits without a > 0, sigma > 0.

<!-- noindex -->
## Notes from my own past mistakes
- Verify the model at time zero: with r set to the curve's forward rate, the model bond must equal the market discount factor for every maturity; assert this early and stop if it fails, since it catches sign or scaling bugs before calibration or pricing.
- The optimizer may stop early if the objective is poorly scaled; monitor the number of iterations and the gradient, and consider scaling errors to basis-point units.
- DV01: apply a parallel zero-rate bump, rebuild the curve (and tree), and leave the model parameters and the swaption strike unchanged; adjusting the strike can flip the sign.
- A bump helper takes its size in one unit: pass 1e-4 to code that adds it, never 1e-4 to code that multiplies by 1e-4 again; print bumped minus base zero rate (must be 1e-4).
<!-- /noindex -->
