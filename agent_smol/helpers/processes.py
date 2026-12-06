"""Ornstein-Uhlenbeck fitting, moments (with optional jumps) and exact simulation, GBM paths, correlated normals, and first-passage (hitting) probabilities of Brownian
motion with drift. Simulators take the standard normal draws z from the caller, so the task's generator, seed and draw
order stay in your hands: draw z exactly as the task says, then pass it in.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.stats import norm


def ou_fit(x, dt, method, resid_ddof, return_residuals=False, pair_mask=None, nan_outside=True):
    """Fit dX = kappa (theta - X) dt + sigma dW by the OLS regression x_{t+1} = a + b x_t + e (x sampled every dt),
    with method "exact" or "euler" and residual variance SSR / (n - resid_ddof), n = number of pairs used, for any
    integer resid_ddof (2: unbiased regression variance, 0: MLE); kappa is per unit of dt's time unit, so half_life =
    ln 2 / kappa is in that unit (years when dt = 1/252) while half_life_steps = half_life / dt counts observations
    (periods, bars, days of data). Returns a dict with kappa, theta, sigma (the
    continuous-time diffusion), half_life (ln 2 / kappa, in dt's unit), half_life_steps (half_life / dt, in
    observations), a, b, resid_sd (sd of the AR(1) residual e, per step),
    n_pairs, mean_reverting (0 < b < 1) and, with return_residuals=True, residuals (the n e's).
    a and b are the LEVELS regression; for the difference form dx_t = alpha + beta x_{t-1} + e, beta = b - 1 and
    alpha = a (same residuals): a task's slope of dx on x is b - 1.

    Mapping to the AR(1) form: theta = a / (1 - b) in both methods; exact: b = e^{-kappa dt}, kappa = -ln(b) / dt,
    resid_sd^2 = sigma^2 (1 - b^2) / (2 kappa); euler: b = 1 - kappa dt, kappa = (1 - b) / dt, resid_sd = sigma sqrt(dt).
    pair_mask (bool, length len(x) - 1) selects which consecutive pairs (x_t, x_{t+1}) enter the regression, for
    instance False at the joins between separate segments. When b is outside (0, 1) the default (nan_outside=True)
    reports kappa, theta, sigma and half_life as nan; with nan_outside=False they are computed from the same formulas
    wherever defined (kappa <= 0 for b >= 1, exact kappa nan for b <= 0, theta nan at b = 1, half_life nan unless
    kappa > 0) and mean_reverting = False flags them."""
    if method not in ("exact", "euler"):
        raise ValueError("method must be 'exact' or 'euler'")
    v = np.asarray(x, float)
    if np.isnan(v).any():
        raise ValueError("x contains NaN")
    x0, x1 = v[:-1], v[1:]
    if pair_mask is not None:
        m = np.asarray(pair_mask)
        if m.dtype != bool or m.shape != x0.shape:
            raise ValueError(f"pair_mask must be a boolean array of length len(x) - 1 = {len(x0)}")
        x0, x1 = x0[m], x1[m]
    if len(x0) - resid_ddof <= 0:
        raise ValueError(f"need more pairs than resid_ddof: {len(x0)} pairs, resid_ddof = {resid_ddof}")
    X = np.column_stack([np.ones(len(x0)), x0])
    (a, b), *_ = np.linalg.lstsq(X, x1, rcond=None)
    e = x1 - (a + b * x0)
    sd = math.sqrt(float(e @ e) / (len(e) - resid_ddof))
    out = {"a": float(a), "b": float(b), "resid_sd": sd, "n_pairs": int(len(e)), "mean_reverting": bool(0 < b < 1)}
    if return_residuals:
        out["residuals"] = e
    nan = float("nan")
    if not 0 < b < 1:
        if nan_outside:
            return {**out, "kappa": nan, "theta": nan, "sigma": nan, "half_life": nan, "half_life_steps": nan}
        theta = float(a / (1 - b)) if b != 1 else nan
        if method == "exact":
            kappa = -math.log(b) / dt if b > 0 else nan
            # b = 1 is Brownian motion: resid_sd^2 = sigma^2 dt
            sigma = (sd / math.sqrt(dt) if b == 1 else sd * math.sqrt(2 * kappa / (1 - b * b))) if b > 0 else nan
        else:
            kappa, sigma = (1 - b) / dt, sd / math.sqrt(dt)
        half_life = math.log(2) / kappa if kappa > 0 else nan
        return {**out, "kappa": kappa, "theta": theta, "sigma": sigma, "half_life": half_life,
                "half_life_steps": half_life / dt}
    if method == "exact":
        kappa = -math.log(b) / dt
        sigma = sd * math.sqrt(2 * kappa / (1 - b * b))
    elif method == "euler":
        kappa = (1 - b) / dt
        sigma = sd / math.sqrt(dt)
    else:
        raise ValueError("method must be 'exact' or 'euler'")
    half_life = math.log(2) / kappa
    return {**out, "kappa": kappa, "theta": float(a / (1 - b)), "sigma": sigma, "half_life": half_life,
            "half_life_steps": half_life / dt}


def ou_moments(x0, kappa, theta, sigma, tau, lam=0.0, mu_j=0.0, sigma_j=0.0):
    """Conditional mean and variance of X_tau given X_0 = x0 for dX = kappa (theta - X) dt + sigma dW + J dN, N Poisson
    with intensity lam and jumps J ~ N(mu_j, sigma_j^2) (lam = 0: plain OU). Returns a dict with mean
    (m + (x0 - m) e^{-kappa tau}, m = (kappa theta + lam mu_j) / kappa), variance (s2 (1 - e^{-2 kappa tau}) / (2 kappa),
    s2 = sigma^2 + lam (mu_j^2 + sigma_j^2)), sd, stationary_mean (m) and stationary_variance (s2 / (2 kappa)).

    tau may be an array (the values are then arrays). kappa = 0 gives the Brownian limits mean x0 + lam mu_j tau and
    variance s2 tau, with nan stationary values; kappa < 0 (explosive) uses the same formulas, stationary values nan.
    The mean is exact for any jump law with mean mu_j and the variance for any with second moment mu_j^2 + sigma_j^2."""
    if lam < 0 or sigma < 0 or sigma_j < 0:
        raise ValueError("lam, sigma and sigma_j must be >= 0")
    t = np.asarray(tau, float)
    if (t < 0).any():
        raise ValueError("tau must be >= 0")
    drift = kappa * theta + lam * mu_j
    s2 = sigma**2 + lam * (mu_j**2 + sigma_j**2)
    if kappa == 0:
        mean, var = x0 + lam * mu_j * t, s2 * t
        m_inf = v_inf = float("nan")
    else:
        m = drift / kappa
        mean = m + (x0 - m) * np.exp(-kappa * t)
        var = s2 * -np.expm1(-2 * kappa * t) / (2 * kappa)
        m_inf, v_inf = (m, s2 / (2 * kappa)) if kappa > 0 else (float("nan"), float("nan"))
    mean, var = np.asarray(mean, float), np.asarray(var, float)
    scal = (lambda a: float(a)) if t.ndim == 0 else (lambda a: a)
    return {"mean": scal(mean), "variance": scal(var), "sd": scal(np.sqrt(var)),
            "stationary_mean": m_inf, "stationary_variance": v_inf}


def correlated_normals(rng, n, corr, layout="paths_by_assets"):
    """Draws n standard-normal vectors with correlation matrix corr (d x d) through its lower Cholesky factor L
    (corr = L L^T). Returns an array of shape (n, d) for layout "paths_by_assets" (Z = rng.standard_normal((n, d))
    first, then Z @ L^T) or shape (d, n) for "assets_by_paths" (Z = rng.standard_normal((d, n)) first, then L @ Z).

    The two layouts consume the generator's stream in a different order, so the same seed gives different numbers:
    pick the one the task describes. rng is a numpy Generator (np.random.default_rng(seed)); with a legacy
    RandomState pass np.random.RandomState(seed), whose standard_normal takes the same shape argument."""
    if layout not in ("paths_by_assets", "assets_by_paths"):
        raise ValueError("layout must be 'paths_by_assets' or 'assets_by_paths'")
    c = np.atleast_2d(np.asarray(corr, float))
    if c.ndim != 2 or c.shape[0] != c.shape[1]:
        raise ValueError("corr must be a square matrix")
    if not np.allclose(c, c.T, atol=1e-12):
        raise ValueError("corr must be symmetric")
    if not np.allclose(np.diag(c), 1.0, atol=1e-12):
        raise ValueError("corr must have a unit diagonal (pass a correlation matrix, not a covariance)")
    try:
        L = np.linalg.cholesky(c)
    except np.linalg.LinAlgError:
        raise ValueError("corr is not positive definite (Cholesky failed); a singular or invalid correlation "
                         "matrix needs an eigenvalue-based factor instead") from None
    d = c.shape[0]
    if layout == "paths_by_assets":
        return rng.standard_normal((int(n), d)) @ L.T
    return L @ rng.standard_normal((d, int(n)))


def ou_paths_exact(x0, kappa, theta, sigma, dt, z):
    """Exact OU simulation x_{t+1} = theta + (x_t - theta) e^{-kappa dt} + sigma sqrt((1 - e^{-2 kappa dt}) / (2 kappa)) z_t
    with standard normals z of shape (n_steps,) or (n_steps, n_paths) drawn by you. Returns n_steps + 1 rows, row 0 = x0."""
    z = np.asarray(z, float)
    decay = math.exp(-kappa * dt)
    # kappa -> 0 is Brownian motion: the variance factor tends to dt
    step_sd = sigma * math.sqrt(dt if kappa == 0 else -math.expm1(-2 * kappa * dt) / (2 * kappa))
    out = np.empty((z.shape[0] + 1,) + z.shape[1:])
    out[0] = x0
    for t in range(z.shape[0]):
        out[t + 1] = theta + (out[t] - theta) * decay + step_sd * z[t]
    return out


def gbm_paths(s0, drift, sigma, dt, z):
    """Exact GBM S_{t+1} = S_t exp((drift - sigma^2 / 2) dt + sigma sqrt(dt) z_t) with standard normals z of shape
    (n_steps,) or (n_steps, n_paths) drawn by you; drift is r - q under the pricing measure. Returns n_steps + 1 rows."""
    z = np.asarray(z, float)
    steps = (drift - 0.5 * sigma**2) * dt + sigma * math.sqrt(dt) * z
    zero = np.zeros((1,) + z.shape[1:])
    return s0 * np.exp(np.concatenate([zero, np.cumsum(steps, axis=0)]))


def bm_max_cdf(m, T, mu, sigma, x0=0.0):
    """P(max_{s<=T} X_s <= m) for X_t = x0 + mu t + sigma W_t (reflection principle): for m >= x0,
    N((m - x0 - mu T) / (sigma sqrt T)) - exp(2 mu (m - x0) / sigma^2) N((-(m - x0) - mu T) / (sigma sqrt T)); 0 below x0."""
    a = np.asarray(m, float) - x0
    sq = sigma * math.sqrt(T)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        # the reflected term in log space: exp(2 mu a / sigma^2) alone overflows for low sigma and a far level
        reflected = np.exp(2 * mu * a / sigma**2 + norm.logcdf((-a - mu * T) / sq))
        val = norm.cdf((a - mu * T) / sq) - reflected
    val = np.where(a >= 0, np.clip(val, 0.0, 1.0), 0.0)
    return val if val.ndim else float(val)


def bm_min_cdf(m, T, mu, sigma, x0=0.0):
    """P(min_{s<=T} X_s <= m) for X_t = x0 + mu t + sigma W_t: 1 for m >= x0, else the reflection formula (the max of -X)."""
    m = np.asarray(m, float)
    val = 1.0 - np.asarray(bm_max_cdf(-m, T, -mu, sigma, -x0))
    val = np.where(m >= x0, 1.0, val)
    return val if val.ndim else float(val)


def first_passage_cdf(level, T, mu, sigma, x0=0.0):
    """P(X hits `level` by time T) for X_t = x0 + mu t + sigma W_t, from above or below as level lies; for a GBM
    barrier use X = ln S with mu = drift - sigma^2 / 2 and level = ln H."""
    if level >= x0:
        return 1.0 - float(bm_max_cdf(level, T, mu, sigma, x0))
    return float(bm_min_cdf(level, T, mu, sigma, x0))


def first_passage_pdf(level, t, mu, sigma, x0=0.0):
    """Density of the first time X_t = x0 + mu t + sigma W_t hits `level` (inverse Gaussian):
    |a| / (sigma sqrt(2 pi t^3)) exp(-(a - mu t)^2 / (2 sigma^2 t)), a = level - x0 (vectorized over t > 0)."""
    t = np.asarray(t, float)
    a = level - x0
    val = abs(a) / (sigma * np.sqrt(2 * np.pi * t**3)) * np.exp(-((a - mu * t) ** 2) / (2 * sigma**2 * t))
    return val if val.ndim else float(val)
