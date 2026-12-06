---
name: credit-and-loss-models
description: Credit risk and loss models: CDS hazard-rate bootstrapping and survival curves, Merton structural model and distance to default, CVA from exposure and default probabilities, rating transition and generator matrices, homogeneity tests, CreditMetrics, Vasicek, granularity adjustment, Euler ES, compound Poisson (frequency-severity) aggregate and operational losses by Panjer or FFT. Use when a task estimates default probabilities, hazard rates or rating migrations, prices credit risk, simulates credit portfolio losses, or builds an aggregate loss distribution.
---
# Credit and loss models: the process

## 1. Pin down before coding (one # comment each, quoting the task)
- Rating order (best to default), absorbing default, treatment of withdrawn (NR) and censored firms.
- Seed, draw order (systematic factor(s) first, then idiosyncratic, unless stated), number of draws; correlated
  factors: helpers.processes.correlated_normals (states its draw order).
- Grid h, severity discretisation (rounding or mass dispersal), grid length, VaR and ES rule.
- Loss sign and units (EAD x LGD, or value change on revaluation by rating).

## 2. Build in this order
1. Cohort matrix: P_ij = N_ij / N_i over firms rated i at period start (NR / censored excluded from N_i);
   rows sum to 1; default row = e_D. T years: np.linalg.matrix_power(P, T).
2. Generator: G = real(scipy.linalg.logm(P)); set negative off-diagonals to 0, then diagonal =
   -(sum of off-diagonals). Report max|expm(G) - P|. Duration estimator: G_ij = N_ij / (time spent in i).
3. Time homogeneity: chi2 = sum_t sum_ij N_i(t) (p_ij(t) - p_ij)^2 / p_ij over cells with p_ij > 0 (drop
   sparse cells, say how many); df = sum_i (T - 1)(k_i - 1), k_i = cells kept in row i. Markov test: split
   by previous rating and compare with the pooled matrix the same way. The task's test wins; common variants:
   this pooled chi-square, or one contingency test per origin rating that drops destination columns with total
   count < 5.
4. Portfolio model, loss distribution, then VaR / ES and contributions.

## 3. Key formulas
- CreditMetrics thresholds from the LEFT (low-X) tail, cumulating from the worst rating: default if
  X < z_D = N^-1(p_D); z_k = N^-1(P(new rating k or worse)), so z_D < z_CCC < ... ; with ratings indexed
  0 = best, new rating = number of thresholds above X; X = sqrt(rho) Z + sqrt(1 - rho) e (multi-factor:
  X = b'Z + sqrt(1 - b'b) e). Revalue each obligor at its new rating; loss = V0 - V by default (some tasks count only default losses, LGD x exposure: follow the task).
- Vasicek: p(z) = N((N^-1(pd) - sqrt(rho) z) / sqrt(1 - rho)); large-pool alpha-quantile
  N((N^-1(pd) + sqrt(rho) N^-1(alpha)) / sqrt(1 - rho)): helpers.risk.vasicek_conditional_pd,
  vasicek_quantile_pd.
- Gordy GA (x = -z, h = phi): GA = -1/(2 h(x_q)) d/dx[h(x) s2(x) / mu'(x)] at x_q = N^-1(alpha),
  mu(x) = E[L|x], s2(x) = Var[L|x] (homogeneous pool of n: s2(x) = p(x)(1 - p(x))/n, a function of x, times
  LGD^2 if LGD != 1); VaR ~ mu(x_q) + GA. If the task gives its own formula (e.g. a simplified Gordy
  adjustment), use it.
- Compound Poisson(lam), rounding: f_0 = F(h/2), f_k = F((k + 0.5)h) - F((k - 0.5)h).
  Panjer: g_0 = exp(-lam (1 - f_0)), g_s = sum_{j=1..s} (lam j / s) f_j g_{s-j}.
  FFT: zero-pad f to >= 2x the grid, g = real(ifft(exp(lam (fft(f) - 1)))), keep the first part.
- VaR = smallest x with F(x) >= alpha. ES: the task's definition wins; common variants: E[S | S > VaR] (strict),
  E[S | S >= VaR], or tail mass exactly 1 - alpha:
  (sum_{x > VaR} x p(x) + VaR (F(VaR) - alpha)) / (1 - alpha): helpers.risk.discrete_var_es.
- Euler ES: each position's mean loss over the portfolio tail scenarios, summing to ES:
  helpers.risk.es_contributions. Scenario VaR / ES: historical_var, historical_es.

## 4. Checks before saving
- Transition rows sum to 1; generator rows sum to 0 with off-diagonals >= 0.
- Simulated migration frequencies match the row within MC error.
- Panjer and FFT agree to ~1e-10 or better once padded; the remaining gap is truncated tail mass; mass ~1; mean = lam x mean of discretised severity.
- Large-pool simulated default-rate quantile is near Vasicek; ES >= VaR.

## 5. Common traps
- Thresholds built from the best-rating tail flip the rating order (marginal frequencies still match, but
  default then rises with Z, the opposite of Vasicek p(z)).
- FFT without padding wraps tail mass onto small losses.
- logm of a matrix with zeros gives negative off-diagonals: apply the fix.
- Idiosyncratic draws before the systematic factor change every seeded number.
<!-- noindex -->

## 6. CDS, Merton, CVA, operational loss (the task's definition wins)
- CDS: Q(t) = exp(-integral of hazard); piecewise-constant hazards bootstrapped tenor by tenor, brentq on each
  so its par spread gives zero MTM. Premium leg = s (sum delta_i DF(t_i) Q(t_i) + accrued-on-default
  sum DF(mid) (Q(t_{i-1}) - Q(t_i)) delta_i / 2); protection = (1 - R) sum DF(mid) (Q(t_{i-1}) - Q(t_i)) on a
  fine grid. Check: hazard ~ s / (1 - R). Upfront = protection - coupon x risky annuity.
- Merton: solve E = V N(d1) - D e^{-rT} N(d2) and sigma_E E = N(d1) sigma_V V jointly (fsolve from V = E + D,
  sigma_V = sigma_E E / (E + D)); DD = (ln(V/D) + (mu - sigma_V^2/2) T) / (sigma_V sqrt T) (risk-neutral mu = r),
  PD = N(-DD). KMV default point: short-term + 0.5 long-term debt.
- CVA (unilateral) = (1 - R) sum EE(t_i) DF(t_i) (Q(t_{i-1}) - Q(t_i)); drop DF if EE is already discounted.
  EPE = time average of EE; PFE = a quantile of exposure max(V, 0) per date.
- Operational loss: N ~ Poisson, lognormal severity. MC vectorised: N = rng.poisson(lam, n), one draw
  X of size N.sum(), S = np.bincount(np.repeat(np.arange(n), N), weights=X, minlength=n). Panjer on the
  rounded severity (section 3); VaR 99.9% from both should agree within the grid h.
- Severities: numpy rng.pareto(a) is Lomax (Pareto II, starts at 0); classical Pareto with minimum x_m:
  x_m * (1 + rng.pareto(a)) or scipy.stats.pareto(b=a, scale=x_m); lognormal: scipy.stats.lognorm(s=sigma,
  scale=exp(mu)), mean exp(mu + sigma^2/2). Check the sample mean against the theoretical one.
- scipy.stats.chi2_contingency: drop all-zero rows and columns first (it raises on zero expected counts); if df is
  then 0, report statistic 0, p-value 1, not rejected (never NaN), unless the task says otherwise.
<!-- /noindex -->

<!-- noindex -->
## Notes from my own past mistakes
- Map ratings the same way in every input before aggregating; after dropping a column (NR) renormalise each row, so deviation rows sum to 0.
- Hidden-default correction per fine rating (CCC, CC, C each): hidden = max(true - visible, 0), added to the merged row's Default.
- Cohort homogeneity tests: filter sparse destinations per starting rating across its cohorts; 0 degrees of freedom gives statistic 0 and p-value 1.0, never NaN.
- A summary total equals the sum of its table (total_transitions = sum of the cohort sizes of non-default rows).
- CreditMetrics thresholds are norm.ppf of cumulative probabilities (50% gives about 0); the simulated default rate must match the portfolio-weighted PD.
- A per-group mean loss is the group's total loss per simulation averaged over simulations; the group rows sum to the portfolio mean loss.
- Compound Poisson FFT: Var S = lam E[X^2] (not lam Var X); double the span until the high quantile lies in the first half of n h (else the tail aliases); check VaR and ES against a seeded Monte Carlo.
- Generator from a one-period transition matrix: helpers.risk.generator_from_transition(P) (logm, negative off-diagonals to 0, diagonal = minus the OFF-diagonal row sum, absorbing rows 0); apply per-row corrections by every fine label before merging categories.
<!-- /noindex -->
