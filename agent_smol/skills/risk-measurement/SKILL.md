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
  and helpers.garch dist="t", has variance 1, scale = sqrt((df - 2) / df); but a sample 'standardized, no location/scale
  transformation' is the raw standard_t draw, never divided by sqrt(df / (df - 2))), the EWMA lambda, the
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
- Any other density (a mixture, a fitted pdf): VaR = brentq(lambda x: cdf(x) - alpha, lo, hi); ES = quad(lambda x: x * pdf(x),
  VaR, np.inf)[0] / (1 - alpha). Never a hand closed form: a N(0, s^2) part's tail mean is s * phi(v / s), not s^2 * phi(v / s).
- EWMA variance: helpers.risk.ewma_variance (lam, init, timing)
- age-weighted HS: w = helpers.risk.age_weights(n, lam) (newest last), then weighted_var_es(-returns, w, alpha): it takes losses, never returns
- Student-t by MLE: df, loc, scale = scipy.stats.t.fit(x) (that order; "MLE" rules out moments), then student_t_var_es(loc, scale, df, alpha, space)
- Sample a 'Student-t, standardized, no location/scale transformation' (or 'standard t'): standard_t(df) as drawn,
  scale 1; rescale by sqrt((df - 2) / df) only when the task says unit variance or variance 1.
- KDE quantile / ES on a grid: span sample min - 1 .. max + 1 (or +-5 bandwidths), never mean +- k std (cuts a heavy
  tail); ES = integral of x kde(x) from VaR to the grid end / (1 - alpha).
- GPD tail: helpers.risk.gpd_var_es; a discrete loss distribution: discrete_var_es
- backtests: helpers.risk.kupiec_pof, christoffersen, with p = 1 - confidence (0.01 for a 99% VaR); GARCH(1,1): helpers.garch; copulas: helpers.copula
  Call them, never hand-roll: every LR = -2 ln(L_null / L_alt) >= 0; a negative LR or a p-value of exactly 1.0 means the log-likelihood difference is flipped;
  an independence LR in the hundreds (p-value 0) at a ~1% hit rate means the null likelihood was lost.
- Rolling one-day-ahead backtest, N losses, window W: day t uses losses t-W..t-1 for t = W..N-1, so N - W days
  (range(W, N), not range(W, N - 1)), exactly: `for t in range(W, N): win = losses[t - W:t]; hit.append(losses[t] > var_from(win))`
  (the day after the window is losses[t], never losses[t + 1]; len(hit) == N - W).
<!-- noindex -->
- GARCH with the arch package (when the task says so): res = arch_model(100 * r, mean=<stated>, vol="GARCH", p=1,
  q=1).fit(disp="off"); omega / 1e4, conditional_volatility / 100, one-step variance
  res.forecast(horizon=1).variance.iloc[-1, 0] / 1e4. arch starts the recursion from its backcast;
  helpers.garch.garch11_fit(r, mean=..., init="backcast") matches it and is then the check.
- arch's res.conditional_volatility is already a standard deviation (in the units of the input, so / 100 for percent returns): never take its square root. A one-step-ahead forecast is the forecast, not the last in-sample value.
- A task's EWMA smoothing alpha corresponds to lam = 1 - alpha.
- An estimation-window parameter (N days) for EWMA or another estimator: run it on the last N rows only (EWMA seeded
  with that window's first r r'), not N warm-up rows then the rest of the sample; a parameter a given script ignores is a bug.
  Code: X = R[-N:]; S = np.outer(X[0], X[0]); recurse over X[1:], even though textbook RiskMetrics runs on all rows.
- Fits repeated over many rolling windows: use the fast library call (scipy.stats.genpareto.fit(y, floc=0), arch with disp="off") and time one window first. If the task names a fitting method (e.g. scipy genpareto.fit), the task's method wins;
  otherwise slower fits that add standard errors (helpers.risk.gpd_fit) suit a single final fit.
  Each fit costs ~0.035 s: 1000 windows x 3 fits ~ 110 s, over one 120 s run. Save the full-sample files BEFORE the loop, then
  run the loop resumably, ~300 windows per run (delete bt.json if the loop body changes):
  `bt = json.load(open('bt.json')) if os.path.exists('bt.json') else {'t': W, 'hits': {m: [] for m in methods}}`
  `for t in range(bt['t'], min(bt['t'] + 300, N)): ...; bt['hits'][m].append(bool(loss[t] > var_t[m]))`
  `bt['t'] = min(bt['t'] + 300, N); json.dump(bt, open('bt.json', 'w')); print(bt['t'], N)` (rerun until bt['t'] == N).
  Never wrap a fit in a bare except with a fallback value: count and print the failures.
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
- Microstructure noise (Bandi-Russell): per day omega^2 = RV / (2 n) of the highest-frequency returns
  (helpers.realized_vol.bandi_russell_noise_variance), not a kurtosis-adjusted variant; corrected RV_f = RV_f - 2 n_f omega^2
  (bias_corrected_rv). Check omega^2 > 0 and corrected RV < RV: a negative noise variance means the wrong estimator.
- EWMA "current" / "as of the last date" variance runs through the last return: ewma_variance(..., timing="ex_post")[-1].
  RiskMetrics / EWMA VaR = z sigma (zero mean); VaR from a fitted normal or t keeps the mean: -mu + z sigma
  (normal_var_es(mu, sigma, alpha, space), student_t_var_es(mu, scale, df, alpha, space); space="returns" by
  default: with loss data pass space="losses", never a loss mean as a return mean).
- OU / mean reversion with kappa = -beta / dt (dt in years): `half_life_periods = np.log(2) / (kappa * dt)`,
  `half_life_days = half_life_periods / periods_per_day`; np.log(2) / kappa alone is in YEARS (ou_fit: half_life
  is in dt's unit, half_life_steps in periods). ou_fit regresses LEVELS
  x_{t+1} = a + b x_t; a task that writes the DIFFERENCE regression dx_t = alpha + beta x_{t-1} reports
  beta = b - 1 (negative when mean-reverting) and alpha = a, same residuals: report the task's form.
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
- A half-life in periods is ln 2 / (kappa dt), near ln 2 / -ln(lag-1 autocorrelation); far below 1 means it is in
  kappa's year units. An OLS fit on (x_{t-1}, x_t) pairs reports n - 1 observations.

## 5. Common traps
- Two methods that return the same number: one of them is a stand-in.
- A GPD fitted to excesses has location 0 (genpareto.fit(excess, floc=0)).
- GARCH on returns multiplied by 100 gives omega in percent squared; report omega = res.params['omega'] / 1e4, long_run_var = omega / (1 - alpha - beta),
  sigma2 = (res.conditional_volatility / 100) ** 2 (a daily long-run variance is ~1e-4, not ~1).

<!-- noindex -->
## Notes from my own past mistakes
- A half-life ln(2)/kappa is in kappa's time unit (helpers.processes.ou_fit(...)['half_life_steps'] for steps); convert every time-based quantity consistently. With kappa = -beta / dt (dt in years): `half_life_periods = np.log(2) / (kappa * dt)` (= ln 2 / -beta, a few steps, never ln 2 / kappa) and `half_life_days = half_life_periods / periods_per_day`. A fit block's num_observations is the regression row count len(np.diff(x)) = n - 1, not the series length.
- OU with jumps: helpers.processes.ou_moments (jumps mean-revert, no lam tau term); Var(tau) < stationary variance at every horizon.
- A clamp applies to the reported value, e.g. VaR = max(loss quantile, 0).
- Report regression outputs in the parametrisation of the task's own equation.
- Helper defaults may differ from the task's convention: pass it (normal_var_es / student_t_var_es with space="losses" for losses, "returns" for returns). Helpers return (VaR, ES) in that order.
- Rolling backtest: forecast the next day's volatility (one-step forecast), not the last in-sample one.
- VaR = -(quantile of returns at 1 - confidence), a positive loss; ES = mean loss beyond VaR from the same sample, so ES >= VaR.
- GARCH: a fit with warnings or stuck at its start values failed; fitted on returns x 100, omega / 100^2 goes back to decimals; check alpha, beta >= 0, alpha + beta < 1, omega / (1 - alpha - beta) near the sample variance.
- Chained scalings (annualize, then scale to the VaR horizon): apply every step and print the intermediates.
- Delta-gamma(-vega) VaR, write: s = S0 * sig_ann / np.sqrt(252); v_d = z * abs(n * delta) * s; v_g = 0.5 * n * gamma * (z * s) ** 2; v_v = z * abs(n * vega) * vol_sd_1d; VaR = np.sqrt(v_d**2 + v_g**2 + v_v**2); share_k = 100 * v_k**2 / sum of squares. Never n * delta * sigma_1d (no S0) or contracts x price. A delta share near 0% of variance means delta was multiplied by a return sd.
- When the task says to scale the 1-day VaR by sqrt(h), multiply the final 1-day VaR (mean term included) by sqrt(h); do not rebuild it as mu h + z sigma sqrt(h).
- Several methods in one task: a "fit a normal" method keeps its fitted mean (z sigma - mu), but an EWMA / RiskMetrics VaR from "the current variance, assuming conditional normality" is zero-mean, z sigma_EWMA x notional: never carry the sample mean into it.
- A GARCH fit whose alpha and beta equal the optimizer's start values (e.g. 0.1 and 0.88) never moved: refit on returns x 100 and convert omega back (/ 100^2).
- "Fit on raw returns, do not rescale" asks for native-unit parameters: arch with rescale=False on daily decimals often stays at its start values (alpha 0.1, beta 0.8); helpers.garch.garch11_fit (rescales internally, exact) or a x100 fit converted back gives the same MLE in native units.
- Mixture likelihood (Poisson-weighted normals as in jump-diffusion, regime mixtures): loglik = sum_i log(sum_n w_n phi_n(x_i)), via scipy.special.logsumexp over n; never sum the per-component logs. Daily-return densities exceed 1, so a correct loglik over years of data is positive (thousands).
- A parameter the task fixes from data rather than optimising (drift mu = mean(x)/dt, "not optimized") still enters every term the task's density writes with it (mean (mu - sigma^2/2 - lam kbar) dt + n mu_J): hold it fixed, never drop it (the jump mean then absorbs the drift and every price moves).
- Mixture or categorical sampling: draw u ~ U(0,1) and pick the component by inverse CDF in the order the task lists them (searchsorted(cumsum(p), u), so u < p_1 is the first listed component); draw each component's values in that order.
- Every arch GARCH fit on daily decimal returns, stated or not: arch_model(100 * r, ...) then convert back. On raw decimals (rescale None or False) arch stays near its start grid (alpha 0.01/0.05/0.1/0.2, alpha + beta 0.5/0.7/0.9/0.98) with flag 0 and no warning.
- GARCH(1,1) with no mean model stated: mean='Zero' (r_t = sigma_t z_t, the textbook form), not arch's default 'Constant'.
<!-- /noindex -->
