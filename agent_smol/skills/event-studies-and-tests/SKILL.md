---
name: event-studies-and-tests
description: Event studies and econometric test statistics: market-model abnormal returns, CAR and CAAR, earnings surprise and SUE, Patell, BMP, Kolari-Pynnonen, Corrado rank and sign tests, GRS, Durbin-Watson, VIF, Newey-West HAC errors, Fama-MacBeth, regression diagnostics. Use when a task measures abnormal returns or surprises around events, runs factor regressions, or computes a named test statistic.
---
# Event studies and test statistics: the process

## 1. Pin down before coding (one # comment each, quoting the task)
- Windows by trading-day index around the event day 0 (not calendar days): estimation [-a, -b], event [-c, +d],
  any gap; an event on a non-trading day maps to the next trading day unless stated. Print L (estimation length).
- Model: market model (default), market-adjusted or mean-adjusted; simple or log returns.
- Test, side (one/two), variance divisors (ddof), Newey-West lags and whether p-values use N(0,1) or t.

## 2. Build in this order
1. Align firm and market returns; locate day 0 per firm; drop firms with too few estimation days (print count).
2. Market model OLS on the estimation window only: a_i, b_i, s_i^2 = SSR / (L - 2).
3. AR_it = R_it - a_i - b_i Rm_t; CAR_i = sum of AR over the event window; CAAR = mean_i CAR_i.
4. Test statistics, then the tables.

## 3. Key formulas (tau = event-window days, N = firms)
- Cross-sectional t = CAAR / (sd(CAR, ddof=1) / sqrt(N)).
- Patell: C_t = 1 + 1/L + (Rm_t - mean Rm)^2 / sum(Rm - mean Rm)^2 (estimation-window means);
  SAR_it = AR_it / (s_i sqrt(C_t)); CSAR_i = sum_t SAR_it / sqrt(tau);
  Z = sum_i CSAR_i / sqrt(N (L-2)/(L-4)).
- BMP: t = mean(SCAR) / (sd(SCAR, ddof=1) / sqrt(N)) with SCAR_i = CAR_i / sqrt(s_i^2 (tau + tau^2/L +
  (sum_t (Rm_t - mean Rm))^2 / Sxx)) (one day: SAR_i0); mean Rm and Sxx = sum(Rm - mean Rm)^2 come from the
  estimation window, the sum over t from the event window.
- Kolari-Pynnonen: BMP * sqrt((1 - r_bar) / (1 + (N-1) r_bar)), r_bar = mean pairwise correlation of the
  estimation residuals. The task's formula wins; common variants: r_bar from standardized residuals, or the
  adjustment applied to the Patell Z.
- Corrado: rank each firm's AR over estimation + event (T days); D_it = K_it - (T+1)/2; Dbar_t = mean_i D_it;
  S with no formula given: pooled sqrt(mean over all i, t of D_it^2) / sqrt(N) (code in the notes below; the
  time-series sqrt(mean_t Dbar_t^2) is the variant); day 0: Dbar_0 / S; window: sum_t Dbar_t / (sqrt(tau) S). The task's
  formula wins; common variants: the generalised rank test (Kolari-Pynnonen 2011: rank standardized residuals
  with the event-window CAR as one extra day), or, for unequal lengths T_i, standardized ranks: rank within each event's
  own series, U_it = K_it/(T_i+1) - 0.5, N_t = events with data on day t, Ubar_t = mean_i U_it,
  S = sqrt(mean over pooled days of N_t Ubar_t^2); day 0: sqrt(N_0) Ubar_0 / S (without the N_t weights z is too
  small when N_t varies; check under the null by simulation: z ~ N(0,1)).
- Sign: Z = (N_pos - N p) / sqrt(N p (1-p)), p = 0.5 unless the task estimates it.
- GRS (K factors, T x K factor matrix F, mu = its column means): GRS = ((T-N-K)/N) a' Sigma^-1 a / (1 + mu'
  Omega^-1 mu), Sigma = E'E/T, Omega = (F - mean F)'(F - mean F)/T (ML); GRS ~ F(N, T-N-K). Helper:
  helpers.regression.grs_test(alphas, resid, factors) (factor_ddof=0 is this ML form).
- DW = sum (e_t - e_{t-1})^2 / sum e_t^2. VIF_j = 1 / (1 - R2_j), X_j on the other regressors plus a constant.
- Newey-West lags: as stated, else floor(4 (T/100)^(2/9)) (or floor(0.75 T^(1/3)) if named).
- HAC written as (X'X)^-1 S (X'X)^-1, S = sum e_t^2 x_t x_t' + Bartlett terms (sums, no T/(T-k)): helpers.regression.ols(y, X, True, 'newey_west', lags=m, small_sample=False); never divide S by T, never use_correction=True.
- Fama-MacBeth: cross-sectional OLS per period, then mean of each coefficient, se = sd(ddof=1)/sqrt(T)
  or Newey-West. Helpers: helpers.regression.ols (classical/White/Newey-West), newey_west_mean, fama_macbeth.
<!-- noindex -->
  Models sharing controls, expanding-window OOS forecasts after the first N calendar months, write exactly:
  `months = np.sort(df['date'].unique())`; `for m, sig in signals.items():` / `cols = controls + sig; hist = []` (every model keeps the controls)
  `for d, g in df.groupby('date', sort=True):` / `g = g.dropna(subset=[target] + cols)` (this model's own rows); `if len(g) < min_n: continue`
  `X = g[cols]; sd = X.std(ddof=0); A = np.c_[np.ones(len(g)), ((X - X.mean()) / sd.where(sd > 0)).fillna(0.0)]` (the task's ddof)
  `if hist and d > months[N - 1]: pred = A @ np.mean(hist, 0)` (BEFORE storing this month's fit: no look-ahead), then sort pred:
  `r = np.empty(len(g), int); r[np.lexsort((g[id_col].to_numpy(), pred))] = np.arange(len(g)); q = np.minimum(K, K * r // len(g) + 1)`
  `b = np.linalg.lstsq(A, g[target].to_numpy(float), rcond=None)[0]; hist.append(b)` (burn-in months' slopes enter hist too).
<!-- /noindex -->

## 4. Checks before saving
- Recompute one firm by hand: its window dates, beta, AR on day 0.
- With no event effect the statistics sit near 0; |Z| above about 10 means a scale bug.
- DW in [0, 4]; VIF >= 1; GRS >= 0.

## 5. Common traps
- Counting windows in calendar days, or estimating the model on data that overlaps the event window.
- s_i with ddof 1 instead of L - 2; forgetting C_t; adding SARs without dividing by sqrt(tau).
- Same-day events are cross-correlated: plain BMP and t over-reject; use Kolari-Pynnonen if asked.
- GRS with sample (T-1) covariances when the task says ML, or the reverse.
<!-- noindex -->

## 6. Regression diagnostics and correlation tests
- Leverage h_ii: diagonal of the hat matrix H = X (X'X)^-1 X' (X with the constant; p = its columns).
  Internally studentized r_i = e_i / (s sqrt(1 - h_ii)), s^2 = SSR/(n-p); externally studentized t_i uses
  s_(i)^2 = (SSR - e_i^2/(1 - h_ii)) / (n-p-1) instead. Cook's D_i = r_i^2 h_ii / (p (1 - h_ii)).
  Cross-check with statsmodels OLSInfluence (hat_matrix_diag, resid_studentized_internal/external, cooks_distance).
- Two independent correlations: z = (atanh r1 - atanh r2) / sqrt(1/(n1-3) + 1/(n2-3)), p from N(0,1) (two-sided
  unless stated). A confidence interval for one r is tanh(atanh r +- z_q / sqrt(n-3)).
<!-- /noindex -->
<!-- noindex -->

## 7. Earnings surprise (the task's definition wins)
- Surprise = actual - consensus; percent = surprise / |consensus| (or the task's denominator; guard 0).
- SUE variants: surprise / sd of analyst estimates, or seasonal random walk (EPS_q - EPS_q-4) / sd of that
  difference over the trailing 4-8 quarters. sd = 0: NaN or skip as the task says.
<!-- /noindex -->

<!-- noindex -->
## Notes from my own past mistakes
- Fama-MacBeth with a stated standardization convention: within each period, demean and divide each predictor by its cross-sectional standard deviation (the task's ddof) before the regression; replace zero-std columns with zeros (helpers.regression.fama_macbeth does not z-score). Exactly, per month after the dropna, for the regression and the OOS prediction alike: `sd = X.std(ddof=0); X = ((X - X.mean()) / sd.where(sd > 0)).fillna(0.0)`; check: the intercept then equals that month's mean target in every model on the same rows.
- Treating an expanding window as a pooled OLS regression deviates from the FM toolkit; the forecast slope is the average of earlier cross-sectional slopes, not a single pooled estimate.
- A regression over 'j = a through b' has one row per j: y = x[j] and regressor x[j-1] (taken from before the range for the first j); regressing the range's series[1:] on series[:-1] drops the first j.
- Cosine similarity (e.g. TF-IDF novelty): use dense vectors over the full vocabulary with both norms over all terms; a hand-rolled dict cosine easily leaves keys out of a norm.
- Sign-flip, permutation and bootstrap p-values: the identity draw reproduces the observed statistic, so '>=' counts it, but a refit can land a few ulps below; compare abs(stat_star) >= abs(stat_obs) - 1e-9 * max(1, abs(stat_obs)).
- Kolari-Pynnonen named, the task only saying BMP is 'scaled by sqrt(1 + (N-1) r_bar)': still the full KP factor, t_KP = t_BMP sqrt((1 - r_bar) / (1 + (N-1) r_bar)); r_bar over calendar-aligned estimation residuals. t_BMP is the t of the standardized SCAR_i (section 3), never the plain t of raw CAR or AR.
- Corrado rank test over estimation + event days with no S formula given, write (est_i, evt_i equal-length per event): U = np.vstack([rankdata(np.r_[est_i, evt_i]) / (len(est_i) + len(evt_i) + 1) - 0.5 for each event]); Ubar = U.mean(0); S = np.sqrt(np.mean(U ** 2)) / np.sqrt(len(U)) (pooled over all i and t, independent events; print the time-series np.sqrt(np.mean(Ubar ** 2)) z beside it, a few % apart); k0 = day 0's position in the event window (window [-c, +d]: k0 = c, never 0); z_day0 = Ubar[n_est + k0] / S; z_window = Ubar[n_est:].sum() / (np.sqrt(n_evt) * S).
<!-- /noindex -->
