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
   rows sum to 1; default row = e_D. Pool, then divide ONCE: C = np.sum(C_list, axis=0); n = C.sum(axis=1, keepdims=True);
   P = np.divide(C, n, out=np.eye(len(C)), where=n > 0); assert np.allclose(P.sum(axis=1), 1) (a second /= row sum leaves rows near 0).
   T years: np.linalg.matrix_power(P, T). A horizon list: pd_i = [np.linalg.matrix_power(P, h)[i, D]
   for h in horizons] (h is the year count; P_pow = P_pow @ P once per list entry gives P^4 at h = 5).
   Default correction from a per-label defaults file: true[b] = n_defaults summed over EVERY fine label mapped to
   bucket b; C[b, D] += max(true[b] - C[b, D], 0); cohort sizes and totals are row sums AFTER this correction:
   sizes.append(C.sum(axis=1)[:n_nd]) (the corrected C, never C_raw: hidden defaults were withdrawn issuers that
   rejoin the cohort, so the starting count grows with them).
2. Generator: G = real(scipy.linalg.logm(P)); set negative off-diagonals to 0, then diagonal =
   -(sum of off-diagonals). Report max|expm(G) - P|. Duration estimator: G_ij = N_ij / (time spent in i).
3. Time homogeneity: chi2 = sum_t sum_ij N_i(t) (p_ij(t) - p_ij)^2 / p_ij over cells with p_ij > 0 (drop
   sparse cells, say how many); df = sum_i (T - 1)(k_i - 1), k_i = cells kept in row i. Markov test: split
   by previous rating and compare with the pooled matrix the same way. The task's test wins; common variants:
   this pooled chi-square, or one contingency test per origin rating that drops destination columns with total
   count < 5.
4. Portfolio model, loss distribution, then VaR / ES and contributions. n_sims x n_obligors >= 1e7: never a full
   (n_sims, n_obligors) float matrix; use the chunked loop in section 3 (bool D, loss vector), one append (run=true)
   per scenario that saves its table, then del D.

## 3. Key formulas
- CreditMetrics thresholds from the LEFT (low-X) tail, cumulating from the worst rating: default if
  X < z_D = N^-1(p_D); z_k = N^-1(P(new rating k or worse)), so z_D < z_CCC < ... ; with ratings indexed
  0 = best, new rating = number of thresholds above X; X = sqrt(rho) Z + sqrt(1 - rho) e (multi-factor:
  X = b'Z + sqrt(1 - b'b) e). Revalue each obligor at its new rating; loss = V0 - V by default (some tasks count only default losses, LGD x exposure: follow the task).
- The task's tail wins: "map from the right tail" (default = highest X): thr = norm.ppf(np.cumsum(P[i])[:-1]) over best-first
  columns; new_idx = np.searchsorted(thr, X) (0 = best, last = default, i.e. X > N^-1(1 - p_D)). The mirrored map has the
  same distribution but other seeded VaR / ES.
- Vasicek: p(z) = N((N^-1(pd) - sqrt(rho) z) / sqrt(1 - rho)); large-pool alpha-quantile
  N((N^-1(pd) + sqrt(rho) N^-1(alpha)) / sqrt(1 - rho)): helpers.risk.vasicek_conditional_pd,
  vasicek_quantile_pd. Vector code, PLUS norm.ppf(alpha) (> 0 at 0.99), no z variable:
  pd_a = norm.cdf((norm.ppf(p_def) + np.sqrt(rho) * norm.ppf(alpha)) / np.sqrt(1 - rho)); vasicek_var = (ead * lgd * pd_a).sum();
  a task's h_i(alpha) is this same argument (its GA uses it too).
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
- Simulated migration frequencies match the row within MC error; stay (new == initial) is the largest share. If not,
  the bucket index from the thresholds runs default-first while ratings run best-first: map it back before comparing.
  Rates over (n_sims, n_bonds) pairs by broadcasting, never np.repeat(init_idx, n_sims) vs new_idx.ravel() (bond order):
  up = (new_idx < init_idx).mean(); down = ((new_idx > init_idx) & (new_idx != D)).mean(); dflt = (new_idx == D).mean();
  assert abs(up - np.mean([P[k, :k].sum() for k in init_idx])) < 0.005 (same for down and dflt against P's rows).
- Panjer and FFT agree to ~1e-10 or better once padded; the remaining gap is truncated tail mass; mass ~1; mean = lam x mean of discretised severity.
- Large-pool simulated default-rate quantile is near Vasicek; ES >= VaR.
- Vasicek / IRB VaR (pd_a above): assert vasicek_var > (ead * lgd * p_def).sum() and rises with alpha; below EL means
  z = -norm.ppf(alpha) went into a '+ sqrt(rho) z' formula (the best case).
- VaR tables: df.round({'VaR': 2, 'CVaR': 2}).to_csv(path, index=False); never float_format='%.2f' (0.999 is saved as 1.00).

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
  "visible" there is that fine row's own D/SD/R count; or sum the true defaults of every fine label in the bucket and subtract the bucket's visible total. Never compare one label's true count with the merged row's running Default count, and never take only the bucket's own label from the default-rates file (CC and C defaults then vanish).
- Cohort homogeneity tests: filter sparse destinations per starting rating across its cohorts; 0 degrees of freedom gives statistic 0 and p-value 1.0, never NaN.
- A summary total equals the sum of its table (total_transitions = sum of the cohort sizes of non-default rows, both from the default-corrected counts).
- CreditMetrics thresholds are norm.ppf of cumulative probabilities (50% gives about 0); the simulated default rate must match the portfolio-weighted PD.
- A per-group mean loss is the group's total loss per simulation averaged over simulations; the group rows sum to the portfolio mean loss.
  Code: for k, name in enumerate(groups): m = init_idx == k; mean_loss[name] = loss[:, m].sum(axis=1).mean(); prob_default[name] = is_def[:, m].mean()
  (m from this loop's own variable; never loss[:, m].mean(): a per-bond mean, n_k times too small).
- n_sims x n_obligors near 1e8: each float64 matrix is 0.8 GB and a script run stops at 120 s (full-matrix copula MC: ~75 s; chunked: ~10 s).
  Draw in row chunks (successive draws give the same stream as one big draw), keep a bool default matrix and the loss vector, write:
  `M = rng.standard_normal((n_sims, n_f)) @ L.T; D = np.empty((n_sims, n_obl), bool); loss = np.empty(n_sims)`
  `for s in range(0, n_sims, 10_000): e = rng.standard_normal((min(10_000, n_sims - s), n_obl)); sl = slice(s, s + len(e)); A = np.sqrt(rho) * M[sl][:, fidx] + np.sqrt(1 - rho) * e; D[sl] = A < thr; loss[sl] = D[sl] @ (ead * lgd)`
  (draw order as the task: factors, then idiosyncratic; t copula: W drawn first, A /= np.sqrt(W[sl])[:, None], thr from t.ppf). In the same
  section take what needs D: tail = loss >= var; contrib = (D[tail] * (ead * lgd)).mean(axis=0) (Euler CVaR, sums to the CVaR); then del D
  (99 MB: too big to keep between runs or to np.save in the 64 MB work folder); the loss vectors are kept for later appends.
- Compound Poisson FFT: Var S = lam E[X^2] (not lam Var X); double the span until the high quantile lies in the first half of n h (else the tail aliases); check VaR and ES against a seeded Monte Carlo.
  Size the grid with helpers.risk.compound_poisson_fft (2n padding, span doubling), never from a small pilot-MC quantile with no padding; an FFT ES several % below the MC ES at the top level, the gap growing with alpha (heavy-tailed severity), is a truncated tail: widen the span and rerun.
- Generator from a one-period transition matrix: helpers.risk.generator_from_transition(P) (logm, negative off-diagonals to 0, diagonal = minus the OFF-diagonal row sum, absorbing rows 0); apply per-row corrections by every fine label before merging categories.
<!-- /noindex -->
