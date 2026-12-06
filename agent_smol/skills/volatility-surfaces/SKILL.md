---
name: volatility-surfaces
description: Volatility surfaces and models: option quote cleaning, implied forwards, SVI and no-arbitrage checks, Dupire local volatility, Heston pricing, local-vol Monte Carlo, inverse (coin-margined) options. Use when a task builds or fits a volatility smile or surface, computes local volatility, or prices with Heston or a local-vol model.
---
# Volatility surfaces: the process

## 1. Pin down before coding (one # comment each, quoting the task)
- Quotes: mid or bid/ask, which options are kept (OTM relative to forward or
  spot as the task states; otm_side uses the forward; filters), how the forward is found.
- Variables: k = ln(K/F_T) (not ln(K/S)), total variance w = sigma^2 T, T in the task's day count.
- Model parametrization: SVI raw form and bounds; Heston names (v0, kappa, theta, xi, rho) and quadrature limits.
- Monte Carlo: seed, paths, steps, scheme, barrier monitoring (discrete dates or continuous).

## 2. Build in this order
1. Per expiry: implied forward F = K* + e^{rT}(C - P) at K* = argmin |C - P|; keep puts for K < F, calls for
   K >= F (convert via parity C - P = e^{-rT}(F - K) where needed); helpers.options.parity_forward and otm_side do this.
2. Implied vols with the implied forward: implied_vol(price, S=F, K, T, r, q=r), or brentq on black76(F, K, T, sigma,
   e^{-rT}) - price (black76 returns a price); drop nan (out of bounds).
3. Fit SVI per expiry in (k, w); check butterfly and calendar arbitrage.
4. Local vol, then Heston or Monte Carlo pricing, each checked against a benchmark (section 4).

## 3. Key formulas
- Raw SVI: w(k) = a + b (rho (k - m) + sqrt((k - m)^2 + s^2)); bounds b >= 0, |rho| < 1, s > 0,
  a + b s sqrt(1 - rho^2) >= 0 (w >= 0); wings b (1 + |rho|) <= 2 (Lee).
- Butterfly: g(k) = (1 - k w'/(2w))^2 - (w'^2/4)(1/w + 1/4) + w''/2 >= 0. Calendar: w(k, T2) >= w(k, T1) at each k.
- Dupire (calls, yield q): sigma_loc^2 = (dC/dT + (r - q) K dC/dK + q C) / (0.5 K^2 d2C/dK2).
- Total-variance form, y = ln(K/F_T), w_T taken at fixed y:
  sigma_loc^2 = w_T / (1 - (y/w) w_y + 0.25 (-0.25 - 1/w + y^2/w^2) w_y^2 + 0.5 w_yy).
- Heston CF of ln S_T ("little trap", Albrecher et al.): b = kappa - rho xi i u, d = sqrt(b^2 + xi^2 (i u + u^2)),
  g = (b - d)/(b + d), phi(u) = exp(i u (ln S + (r - q) T) + (kappa theta/xi^2)((b - d) T - 2 ln((1 - g e^{-dT})/(1 - g)))
  + (v0/xi^2)(b - d)(1 - e^{-dT})/(1 - g e^{-dT})).
- Gil-Pelaez: P2 = 1/2 + (1/pi) int_0^inf Re(e^{-iu lnK} phi(u)/(iu)) du; P1 same with phi(u - i)/F;
  call = S e^{-qT} P1 - K e^{-rT} P2. Feller: 2 kappa theta >= xi^2 (report it; pricing still works).
- Local-vol MC: ln S += (r - q - 0.5 s^2) dt + s sqrt(dt) Z, s = sigma_loc(t, .) interpolated on the grid the
  task gives (strike: at K = S; log-moneyness: at ln(S/F_t)), floored.
  Continuous barrier: kill a surviving step with prob exp(-2 ln(S_i/H) ln(S_{i+1}/H)/(s^2 dt)) (Brownian bridge).

## 4. Checks before saving
- Heston with xi small and v0 = theta equals Black-Scholes at sigma = sqrt(theta); call - put = S e^{-qT} - K e^{-rT};
  price stable when the upper limit doubles; agrees with a Monte Carlo (full-truncation Euler) within 3 se.
- Dupire on a flat-vol Black-Scholes grid returns that vol; MC mean of S_T = F_T and reprices the input calls.
- SVI fit on its own generated w recovers the parameters; min g >= 0 on a wide k grid.

## 5. Common traps
- Using ln(K/S) or vol instead of w in SVI; price-space fits without vega weights.
- Dupire with uniform-grid stencils on a non-uniform strike grid, or dividing by a d2C/dK2 near 0: use the
  non-uniform 3-point formulas, mask far wings, floor sigma_loc^2.
- The original Heston CF (d with + sign, g inverted) jumps across the log branch cut at long T: use the form above.
- Integrand singular at u = 0: start at a tiny u > 0; xi -> 0 loses precision (xi^2 divides), test with xi ~ 1e-3.
- Discrete-step barrier MC against a continuous closed form without the bridge or shift.
<!-- noindex -->
- Inverse (coin-quoted) options: premiums c, p are in the coin (usd value = premium * F unless the task says
  spot). If F must be inferred, parity in coin units gives F = D K/(D - (c - p)) (D the discount factor; F =
  K/(1 - (c - p)) at D = 1), at the strike with smallest |c - p|; convert to USD with that F, then invert vols
  (black76 with that F).
- Finite differences (Dupire, SVI derivatives, Greeks): when the task prescribes np.gradient, its edge_order or
  one-sided edges, follow it exactly; otherwise use the non-uniform 3-point formulas above.
- helpers.options.svi_fit(k, w) fits raw SVI with these default bounds from several starts (returns a, b, rho,
  m, sigma, rmse); helpers.options.svi_raw(k, a, b, rho, m, s) evaluates it.
- SVI raw bounds when the task says only "bounds for stability" (a default; the task's bounds win): a > 0 (lower bound
  1e-6, not 0; upper bound max observed w), b in (1e-4, 1), rho in (-0.999, 0.999), m in (-1, 1), s in (1e-3, 1); then check
  a + b s sqrt(1 - rho^2) >= 0.
- Dupire on market or noisy prices: first make calls per maturity non-increasing and convex in K (e.g. lower
  convex envelope) and >= intrinsic max(S e^{-qT} - K e^{-rT}, 0). Self-test: BS calls with constant sigma on the
  task's K x T grid through the same Dupire code give sigma_loc ~ sigma away from the edges.
- Double (multi-factor) Heston (Christoffersen-Heston-Jacobs 2009, independent factors): ln phi(u) = i u (ln S +
  (r - q) T) + sum_j [C_j(u, T) + D_j(u, T) v_j0], each (C_j, D_j) the one-factor terms above (the kappa theta
  and v0 multipliers) with its own kappa_j, theta_j, xi_j, rho_j. Check: factor 2 with v0 = theta = 0 reproduces
  one-factor Heston; Monte Carlo agrees within 3 se.
<!-- /noindex -->

<!-- noindex -->
## Notes from my own past mistakes
- Coin-quoted options: infer each expiry's forward from put-call parity in the premium's own units (F = K/(1 - (C - P)) at the pair with the smallest |C - P|), then convert premiums with that F; never use the spot proxy as the forward or apply USD parity to coin premiums.
- Local vol from known prices or total variance: take derivatives by small bumps around each point (not differences across the output grid); a flat-vol self-test should give sigma to 1e-3 at every point.
- Dupire on market data: choose expiries that span the maturities the outputs name (e.g. a ~0.5Y key) and skip expiries under about a month; implied vol from SVI total variance is sqrt(w / T), never sqrt(w).
- Dupire from SVI in ~10 lines (a 300+ line script costs 3 cut replies and a syntax-error spiral): pick the expiries from OTM
  strike counts first, invert vols only for them (implied_vol ~12 ms per quote), save the calibration and quote files, then:
  `def svi_d(k, p): x = k - p['m']; q_ = np.sqrt(x * x + p['sigma'] ** 2); return p['a'] + p['b'] * (p['rho'] * x + q_), p['b'] * (p['rho'] + x / q_), p['b'] * p['sigma'] ** 2 / q_ ** 3`
  `y = np.log(K / F_i); w, wy, wyy = svi_d(y, p_i); wT = (svi_d(y, p_j)[0] - w) / (T_j - T_i)` (j the next expiry, the previous one for the last)
  `den = 1 - y / w * wy + 0.25 * (-0.25 - 1 / w + y * y / w ** 2) * wy ** 2 + 0.5 * wyy; lv = np.sqrt(np.maximum(wT / den, 1e-8))`
  Flat-vol test by bumps on bs_price (h = 1e-3, dK = K h): `(dC_dT + (r - q) K dC_dK + q C) / (0.5 K^2 d2C_dK2)` gives 0.2000 at 0.2.
- Thousands of quotes: implied_vol per element costs ~6 ms (10k quotes ~ 1-2 min of a 120 s run); vectorised bisection, ~0.2 s:
  `lo, hi = np.full(len(px), 1e-6), np.full(len(px), 5.0)` / `for _ in range(60): mid = 0.5 * (lo + hi); up = bs_price(S, K, T, r, mid, "call", q) > px; hi, lo = np.where(up, mid, hi), np.where(up, lo, mid)`
  `iv = np.where((px > np.maximum(S * np.exp(-q * T) - K * np.exp(-r * T), 0)) & (px < S * np.exp(-q * T)), 0.5 * (lo + hi), np.nan)` (calls; puts: "put", bounds
  max(K e^-rT - S e^-qT, 0) and K e^-rT). Same for svi_fit: time one expiry before looping over all.
- "Select N-M expiries with >= X strikes": filter by the strike count, then keep only N-M of them (not every passing expiry, not the first N by date), at least about a month out, spread to the longest maturity the outputs name, with ATM total variance rising with T (drop an expiry that breaks it); assert the saved count is in range.
- Choosing between two quadratures from their mutual gap: price a reference (Gauss-Legendre, 2x nodes on 2x the range) and keep the scheme closer to it, exactly: `ref = price_gl(K, T0, n=2 * n, upper=2 * upper); chosen = "gauss_legendre" if np.abs(p_gl - ref).max() <= np.abs(p_quad - ref).max() else "scipy_quad"` (never their mean: both are equally far from it, so it picks blindly); a scheme with a call below max(S e^{-qT} - K e^{-rT}, 0) is the wrong one; adaptive quad on a short range or subinterval limit is usually the inaccurate one (deep OTM, short T). Evaluate phi on the whole node array with np.exp (not math.exp) so call and put grids run in seconds; never a Python loop over nodes ([f(u) for u in nodes]) or a quad per grid point: those hit the run time limit.
<!-- /noindex -->
