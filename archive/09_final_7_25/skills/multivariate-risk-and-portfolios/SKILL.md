---
name: multivariate-risk-and-portfolios
description: Multivariate risk and portfolio construction: DCC-GARCH and EWMA covariance, portfolio VaR/ES from a covariance, Euler risk contributions, filtered historical simulation, stationary bootstrap, risk parity, mean-variance, Kelly, Black-Litterman, Gaussian HMM regimes, random-matrix and shrinkage covariance. Use when a task models time-varying correlation, builds or decomposes portfolio weights or risk, detects regimes, or cleans a covariance matrix.
---
# Multivariate risk and portfolios: the process

## 1. Pin down before coding (one # comment each, quoting the task)
- Data: simple or log returns, demeaned or not, covariance ddof, annualization.
- Settings: DCC start Q_0 (usually Qbar = sample corr of z); tau, delta, Omega rule; HMM start values,
  iterations, tolerance; bootstrap block length, seed, draw order.
- Constraints: long-only, sum to 1, leverage, risk budgets b_i (equal unless stated).
- Labels: which HMM state is "state 0" (e.g. lower variance); PCA sign rule.

## 2. Build in this order
1. Returns (rows = dates); GARCH per asset (helpers.garch.garch11_fit or arch); z_it = e_it / sigma_it.
2. Correlation model, then H_t = D_t R_t D_t with D_t = diag(sigma_t).
3. Weights or risk; decompose with helpers.risk.euler_vol_contributions (dict: "component" sums to sigma,
   "percent" sums to 1; compare "percent" with risk budgets) (ES: es_contributions).
Also: helpers.risk.ewma_covariance, helpers.regression.pca, helpers.processes.correlated_normals,
sklearn.covariance.LedoitWolf, arch.bootstrap.StationaryBootstrap.

## 3. Key formulas
- DCC: Q_t = (1-a-b) Qbar + a z_{t-1} z_{t-1}' + b Q_{t-1}; R_t = diag(Q_t)^-1/2 Q_t diag(Q_t)^-1/2;
  a, b >= 0, a+b < 1. Correlation QML: max -0.5 sum_t (log det R_t + z_t' R_t^-1 z_t - z_t' z_t).
- Normal VaR = -w'mu + z_alpha sigma_p, ES = -w'mu + sigma_p phi(z_alpha)/(1-alpha), sigma_p = sqrt(w'Hw).
- FHS: resample whole rows of z (keeps cross-correlation), rescale by forecast sigma_{T+1}.
- Stationary bootstrap (p = 1/L): the task's described draw order wins; with only a seed, a common canonical order
  is idx_0 = rng.integers(T); for i >= 1: idx_i = rng.integers(T) if rng.random() < p else (idx_{i-1} + 1) % T.
  Reuse one index set across days or assets only if the task says so (arch's StationaryBootstrap draws differently).
  "Construct B bootstrap rows", then "for each day t scale each row" says so: ONE index series of length B, reused every day.
- Risk parity: RC_i = w_i (Sigma w)_i / (w'Sigma w) = b_i. Solve y = argmin 0.5 y'Sigma y - sum b_i log y_i,
  y > 0, then w = y / sum y. Inverse vol w_i = (1/sigma_i) / sum(1/sigma_j): ERC only if correlations equal.
- Mean-variance / Kelly: f = Sigma^-1 (mu - r); with risk aversion f / delta; tangency f / sum f.
- Black-Litterman: pi = delta Sigma w_mkt; M = [(tau Sigma)^-1 + P'Omega^-1 P]^-1;
  mu_BL = M [(tau Sigma)^-1 pi + P'Omega^-1 Q] = pi + tau Sigma P'(P tau Sigma P' + Omega)^-1 (Q - P pi);
  posterior return cov = Sigma + M. He-Litterman: Omega = diag(P tau Sigma P').
- HMM: log alpha_t(j) = logsumexp_i(log alpha_{t-1}(i) + log A_ij) + log N(x_t; m_j, s_j);
  loglik = logsumexp_j log alpha_T(j); gamma_t = exp(log alpha + log beta - loglik).
  EM stop: the task's test verbatim: "max|mu_new - mu_old| < tol" is np.max(np.abs(mu_new - mu)) < tol, no sigma_diff term.
- RMT: lambda+ = sigma^2 (1 + sqrt(N/T))^2 (sigma^2 = 1 for correlation); eigenvalues above it are signal.
  Absorption ratio = sum of top k eigenvalues / sum of all.
<!-- noindex -->
- Default ddof by library: np.std / np.var ddof=0, np.cov ddof=1, pandas .std / .var / .cov ddof=1, sklearn
  StandardScaler ddof=0. The task's definition wins; pass ddof explicitly.
- HMM Baum-Welch M-step (2-state Gaussian), from gamma_t(j) and xi_t(i,j) = P(s_t = i, s_{t+1} = j | x):
  pi_j = gamma_1(j); A_ij = sum_{t<T} xi_t(i,j) / sum_{t<T} gamma_t(i); m_j = sum_t gamma_t(j) x_t / sum_t gamma_t(j);
  s2_j = sum_t gamma_t(j) (x_t - m_j)^2 / sum_t gamma_t(j). log xi_t(i,j) = log alpha_t(i) + log A_ij
  + log N(x_{t+1}; m_j, s_j) + log beta_{t+1}(j) - loglik.
  Each E-step uses the CURRENT A, pi, m, s (the re-estimated ones, not the initial matrix). xi_t's normaliser sums
  over both i and j: scipy.special.logsumexp(M) or np.logaddexp.reduce(M, axis=None); np.logaddexp.reduce(M) on a
  matrix reduces axis 0 only (a per-column normaliser). Check sum_ij xi_t(i,j) = 1 and sum_j xi_t(i,j) = gamma_t(i).
- Ex-ante portfolio vol sigma_p = sqrt(w' Sigma w) (Sigma of the same horizon). VaR-scaled sizing: VaR_p =
  z_alpha sigma_p (or the task's VaR); scale = limit / VaR_p, capped as the task says (e.g. min(scale, 1)
  or a leverage cap).
- IPCA (Kelly-Pruitt-Su) ALS, Z_t = N x L characteristics, Gamma L x K: f_t = solve(G'Z_t'Z_t G, G'Z_t'r_t);
  Gamma = solve(sum_t kron(Z_t'Z_t, f_t f_t'), sum_t kron(Z_t'r_t, f_t)).reshape(L, K) (numpy row-major; recovers
  Gamma up to rotation on simulated data). The task's normalisation wins (common: Gamma'Gamma = I with orthogonal factors, or
  rotate by eigenvectors of F'F/T); seed the ALS start with the stated generator; total
  R^2 = 1 - sum e^2 / sum r^2 (uncentred). An unqualified per-period cross-sectional R^2 is centred:
  1 - sum_i e_it^2 / sum_i (r_it - mean_i r_it)^2, averaged over periods.
- IPCA with no start stated: fill missing returns/characteristics with 0 (R = np.nan_to_num(R), Z likewise), then helpers.regression.ipca_als (seeded F0 with unit-length columns, relative-SSR stop, F'F/T eigen-rotation, positive factor means).
- Rolling / out-of-sample PCA: standardise with the training window's mean and std (state ddof), transform new rows
  with the training scaler and loadings, apply the sign rule before use.
- Black-Litterman: views Q, Omega, Sigma and pi in one horizon (annual views / 252 for daily, or scale Sigma up);
  w = (delta Sigma)^-1 mu_BL, then the task's normalisation.
<!-- /noindex -->

## 4. Checks before saving
- Risk contributions sum to 1 and match the budgets to 1e-8.
- BL with Q = P pi (or huge Omega) returns pi.
- Each R_t: unit diagonal, |r_ij| <= 1, eigenvalues >= 0 up to round-off (clip only if the task says so).
- HMM: loglik rises every EM step; gamma and transition rows sum to 1.
- Covariance symmetric positive definite; shrinkage in [0, 1].

## 5. Common traps
- Raw returns instead of z in DCC, Q_t used as R_t, or the -z'z term dropped.
- Multiplying HMM probabilities (underflow); not reordering states after fitting (label switching).
- Sigma where BL needs tau Sigma.
- Resampling each asset separately in FHS or bootstrap (destroys correlation).

<!-- noindex -->
## Notes from my own past mistakes
- Any MLE (e.g. DCC): maximize the log-likelihood (minimize its negative) and check it rises from the initial guess. Write loglik(params) returning +LL and exactly `return -1e10` outside the feasible set (a + b >= 1, slogdet sign <= 0; never -np.inf or nan: L-BFGS-B then stops early, LL below the start's), then exactly: `res = minimize(lambda p: -loglik(p), x0, method='L-BFGS-B', bounds=bnds); ll = loglik(res.x); assert ll > loglik(x0) and not np.allclose(res.x, x0)`; a fit that returns x0 unchanged or a negative correlation LL means the sign is flipped.
- DCC inputs: z = r / sigma_t with arch's res.conditional_volatility (already an sd: never sqrt it; / 100 if fit on percent); print each column's sd of z (about 1) and use Qbar = corr(z); report the maximised correlation LL (with the -z'z term), not the minimised objective.
  One unit for z: `sig = res.conditional_volatility / 100` (fit on 100 * r), then `z = r / sig` with r the decimal returns (percent r over a
  decimal sigma gives z ~100: LL in the 1e5s, a ~ 0, VaR in percent). VaR/ES columns are positive losses.
- DCC likelihood fast (a per-day loop with df.iloc, inv, det costs ~1 s per call and the optimizer times out); batched, ~0.05 s per call:
  `Q = np.empty((T, N, N)); Q[0] = Qbar` / `for t in range(1, T): Q[t] = (1 - a - b) * Qbar + a * np.outer(Z[t - 1], Z[t - 1]) + b * Q[t - 1]`
  `d = np.sqrt(np.diagonal(Q, axis1=1, axis2=2)); R = Q / (d[:, :, None] * d[:, None, :]); q = np.einsum('ti,ti->t', Z, np.linalg.solve(R, Z[:, :, None])[:, :, 0])`
  `ll = -0.5 * np.sum(np.linalg.slogdet(R)[1] + q - np.einsum('ti,ti->t', Z, Z))` (Z = z.to_numpy(); return -1e10 where a + b >= 1).
- Sanity: persistence in (0, 1), backtest violation rate near 1 - confidence; FHS VaR at 99% = -(1st percentile of simulated portfolio returns).
- A 'valid observations' count is the rows left after cleaning, before any 'most recent N' estimation window; rows with a missing value are dropped for it, not filled, unless the task gives a fill rule.
- Threshold or percentile regime labels: start every row at the middle class (or NaN), then assign the tails; print the class fractions next to the cut percentiles.
- An estimation-window parameter (N days) for EWMA or another estimator means: run it on the most recent N rows only, seeded as the script or task says (RiskMetrics: undemeaned returns, outer product of the window's first return); a parameter the script ignores is a bug.
- Leverage of a weight vector is gross exposure sum |w| unless the task defines it.
- Kelly or sizing simulation: draw the assets' simple returns from MVN(sample mean of the raw returns, sample cov) and take r_p = f'r; add no cash leg (1 - sum f) rf and no rf back onto excess draws, unless the task says so. Sharpe told not to subtract rf: mean(r_p) / std(r_p, ddof=1) x sqrt(252) on those returns.
- An abbreviated key next to VaR limits and a confidence level ('var') is the VaR (z x sigma_p, in the limit's units), not the variance.
- Z-scoring before PCA or another scikit-learn-style step with no ddof given: ddof=0 (StandardScaler). Rolling PCA, write:
  `fit = pca(X[t-W:t], standardize=True, ddof=0, sign_rule=("corr_with_col", 0)); pc1_t = pca_transform(fit, X[t:t+1])[0, 0]` (sign_rule: the task's, else
  PC1 aligned with the first column).
- A random start (IPCA/ALS factors, EM, k-means) seeded from params with no generator named: np.random.default_rng(seed).standard_normal(shape), never legacy np.random.seed + randn (different draws). IPCA: F0 is (T, K), Gamma step first, then the F step, stop on the relative change of the residual sum of squares; the unidentified split between Gamma and F (scale, eigenvalues of F'F/T, factor Sharpes) follows that start, so match it exactly.
<!-- /noindex -->
