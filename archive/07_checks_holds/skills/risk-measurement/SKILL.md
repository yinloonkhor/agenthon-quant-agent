---
name: risk-measurement
description: Risk measures and fitted models: VaR and ES (parametric, historical simulation, Monte Carlo), tail and extreme-value fits, maximum likelihood, GARCH-type, EWMA and realized volatility estimators (Parkinson, Garman-Klass, Rogers-Satchell, Yang-Zhang), realized variance, bipower variation and jump tests, mean-reverting (Ornstein-Uhlenbeck) and jump processes, copulas, VaR backtests; specialist skills extend it for credit losses and portfolio risk. Use when a task estimates VaR, ES or volatility, fits a loss, return or price-process model, backtests VaR, or models credit or portfolio risk.
---
# Risk measurement: the process

## 1. Pin down before coding (one # comment each, quoting the task)
- Sign: losses (positive = loss) or returns. VaR and ES are reported as positive losses unless the task's field
  names or text say return quantiles (then negative).
- Tail rule: how the VaR quantile is read ("the smallest x with P(L <= x) >= alpha" is
  np.quantile(losses, alpha, method="inverted_cdf"); for returns VaR = -np.quantile(r, 1 - alpha, method), and with
  discrete methods this can pick a different order statistic than the loss form, so use the form the task states),
  and the ES tail rule (helpers.risk.historical_es tail=): "worst_k" (mean of the k = ceil(n(1-alpha)) largest
  losses), "at_or_above_var" (losses >= VaR), "above_var" (losses > VaR, strictly); for a discrete distribution
  discrete_var_es(es="tail_average") uses tail mass exactly 1 - alpha. The task's definition wins.
- Window: the estimation window, whether the current day is inside it, and the first date that gets a value. In a
  VaR backtest the forecast for day t uses data up to t - 1 and an exceedance is loss > VaR.
- Model settings: the distribution and its parameters (a standard Student-t has scale 1; a standardized t, as for GARCH innovations
  and helpers.garch dist="t", has variance 1, scale = sqrt((df - 2) / df)), the EWMA lambda, the
  start value of any recursion (first squared return, sample variance, or a stated number) and whether today's
  variance already includes today's return, and the horizon rule (sqrt(10) only if the task says so).
- Simulation: generator, seed, draw order and number of draws exactly as stated.

## 2. Build in this order
1. Returns or losses from the inputs as stated (simple or log; positions or weights).
2. One function per named method, each returning VaR and ES for one confidence level.
3. Horizon scaling, then the tables and summary the task names.

## 3. Use the tested helpers (pass the conventions above as arguments)
- historical VaR / ES: helpers.risk.historical_var, historical_es
- normal and Student-t: helpers.risk.normal_var_es, student_t_var_es
- EWMA variance: helpers.risk.ewma_variance (lam, init, timing)
- GPD tail: helpers.risk.gpd_var_es; a discrete loss distribution: discrete_var_es
- backtests: helpers.risk.kupiec_pof, christoffersen, with p = 1 - confidence (0.01 for a 99% VaR); GARCH(1,1): helpers.garch; copulas: helpers.copula
<!-- noindex -->
- GARCH with the arch package (when the task says so): res = arch_model(100 * r, mean=<stated>, vol="GARCH", p=1,
  q=1).fit(disp="off"); omega / 1e4, conditional_volatility / 100, one-step variance
  res.forecast(horizon=1).variance.iloc[-1, 0] / 1e4. arch starts the recursion from its backcast;
  helpers.garch.garch11_fit(r, mean=..., init="backcast") matches it and is then the check.
- arch's res.conditional_volatility is already a standard deviation (in the units of the input, so / 100 for percent returns): never take its square root. A one-step-ahead forecast is the forecast, not the last in-sample value.
- A task's EWMA smoothing alpha corresponds to lam = 1 - alpha.
- Fits repeated over many rolling windows: use the fast library call (scipy.stats.genpareto.fit(y, floc=0), arch with disp="off") and time one window first. If the task names a fitting method (e.g. scipy genpareto.fit), the task's method wins;
  otherwise slower fits that add standard errors (helpers.risk.gpd_fit) suit a single final fit.
- OHLC volatility, per-period variance (the task's definition wins): Parkinson ln(H/L)^2 / (4 ln 2); Garman-Klass
  0.5 ln(H/L)^2 - (2 ln 2 - 1) ln(C/O)^2; Rogers-Satchell ln(H/C) ln(H/O) + ln(L/C) ln(L/O); average, then sqrt.
  Yang-Zhang: var(ln O_t/C_{t-1}) + k var(ln C_t/O_t) + (1 - k) mean(RS), ddof=1, k = 0.34 / (1.34 + (n+1)/(n-1)), n = bars - 1 (overnight returns).
  Annualize by sqrt(periods per year). helpers.realized_vol: close_to_close(close, ddof, log_returns),
  parkinson(high, low), garman_klass / rogers_satchell / yang_zhang(open_, high, low, close), annualize(vol, periods_per_year).
- Historical-simulation VaR of a portfolio: clean the prices first, then r_p = R w with fixed weights (rebalanced
  each day unless the task says otherwise), then historical_var(r_p, alpha, method, "returns").
- Jumps: RV = sum r_i^2 (intraday log returns), BV = (pi/2) sum_{i>=2} |r_i| |r_{i-1}| (BNS default; times n/(n-1)
  only if the task says so): helpers.realized_vol.realized_variance(returns), bipower_variation(returns,
  scale_n_over_n_minus_1=False).
  Jump = max(RV - BV, 0). BNS z = ((RV - BV)/RV) / sqrt(((pi/2)^2 + pi - 5) / n * max(1, TQ / BV^2)),
  TQ = n mu^-3 n/(n-2) sum |r_i r_{i-1} r_{i-2}|^(4/3), mu = 2^(2/3) Gamma(7/6) / Gamma(1/2); reject if z > N^-1(alpha).
- EWMA "current" / "as of the last date" variance runs through the last return: ewma_variance(..., timing="ex_post")[-1].
  RiskMetrics / EWMA VaR = z sigma (zero mean); VaR from a fitted normal or t keeps the mean: -mu + z sigma
  (normal_var_es(mu, sigma, alpha, space), student_t_var_es(mu, scale, df, alpha, space); space="returns" by
  default: with loss data pass space="losses", never a loss mean as a return mean).
- OU / mean reversion: half-life = ln 2 / kappa in kappa's time unit (per year if kappa is annual); in steps
  divide by dt: ln 2 / (kappa dt) (helpers.processes.ou_fit returns both half_life and half_life_steps).
- No quantile rule in the task: numpy's default method="linear"; print the choice.
- arch on raw returns ("no rescaling"): arch_model(r, ..., rescale=False) and check convergence; on 100 * r use the
  conversions above.
- Model selection: AIC = 2k + 2 NLL, BIC = k ln(n) + 2 NLL, k counts every fitted parameter including sigma
  (statsmodels OLS .aic leaves sigma out). Correlation-matrix eigenvalues: Marchenko-Pastur noise edge
  (1 + sqrt(N/T))^2; absorption ratio = top-k eigenvalue sum / sum of all (= N for a correlation matrix).
- Delta-gamma-vega VaR of an option position, one common decomposition (the task's definition wins): independent
  factors, z = N^-1(alpha), underlying move sd s = S sigma_1d, vol move sd v (in vega's units); VaR_delta =
  z |Delta| s, VaR_gamma = 0.5 Gamma (z s)^2, VaR_vega = z |Vega| v; total = sqrt(sum VaR_k^2) x position size;
  variance share_k = VaR_k^2 / sum VaR_j^2. The gamma term is a quantile-level approximation: print a simulated
  P&L quantile next to it (often 20% or more apart; long gamma lands below, short gamma above).
<!-- /noindex -->
If the task gives its own formula, use the formula and print the helper's number next to yours.

## 4. Check before saving
- ES >= VaR, and VaR grows with the confidence level.
- Exceedances of a VaR are close to (1 - alpha) x n.
- Every fitted parameter converged and differs from its start value; a Student-t scale is not the standard
  deviation (std = scale x sqrt(df / (df - 2))).
- Magnitudes: a 1-day 99% VaR of a single stock is usually a few percent of its value.

## 5. Common traps
- Two methods that return the same number: one of them is a stand-in.
- A GPD fitted to excesses has location 0 (genpareto.fit(excess, floc=0)).
- GARCH on returns multiplied by 100 gives omega in percent squared: convert back.

<!-- noindex -->
## Notes from my own past mistakes
- A half-life ln(2)/kappa is in kappa's time unit (helpers.processes.ou_fit(...)['half_life_steps'] for steps); convert every time-based quantity consistently.
- A clamp applies to the reported value, e.g. VaR = max(loss quantile, 0).
- Report regression outputs in the parametrisation of the task's own equation.
- Helper defaults may differ from the task's convention: pass it (normal_var_es / student_t_var_es with space="losses" for losses, "returns" for returns). Helpers return (VaR, ES) in that order.
- Rolling backtest: forecast the next day's volatility (one-step forecast), not the last in-sample one.
- VaR = -(quantile of returns at 1 - confidence), a positive loss; ES = mean loss beyond VaR from the same sample, so ES >= VaR.
- GARCH: a fit with warnings or stuck at its start values failed; fitted on returns x 100, omega / 100^2 goes back to decimals; check alpha, beta >= 0, alpha + beta < 1, omega / (1 - alpha - beta) near the sample variance.
- Chained scalings (annualize, then scale to the VaR horizon): apply every step and print the intermediates.
- Delta-gamma VaR: the 1-day move sd is S0 x annual vol / sqrt(252), not the return sd; multiply by the number of contracts.
- When the task says to scale the 1-day VaR by sqrt(h), multiply the final 1-day VaR (mean term included) by sqrt(h); do not rebuild it as mu h + z sigma sqrt(h).
- A GARCH fit whose alpha and beta equal the optimizer's start values (e.g. 0.1 and 0.88) never moved: refit on returns x 100 and convert omega back (/ 100^2).
<!-- /noindex -->
