"""Ornstein-Uhlenbeck fitting and exact simulation, GBM paths, and first-passage (hitting) probabilities of Brownian
motion with drift. Simulators take the standard normal draws z from the caller, so the task's generator, seed and draw
order stay in your hands: draw z exactly as the task says, then pass it in.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.stats import norm


def ou_fit(x, dt, method, resid_ddof):
    """Fit dX = kappa (theta - X) dt + sigma dW by the OLS regression x_{t+1} = a + b x_t + e (x sampled every dt),
    with method "exact" or "euler" and residual variance SSR / (n - resid_ddof) (2: unbiased regression variance,
    0: MLE). exact: kappa = -ln(b) / dt, sigma = sd(e) sqrt(2 kappa / (1 - b^2)); euler: kappa = (1 - b) / dt,
    sigma = sd(e) / sqrt(dt); theta = a / (1 - b) in both. Returns a dict with kappa, theta, sigma, half_life
    (ln 2 / kappa), a, b, resid_sd and mean_reverting (0 < b < 1; otherwise kappa, theta, sigma and half_life are nan)."""
    if method not in ("exact", "euler"):
        raise ValueError("method must be 'exact' or 'euler'")
    v = np.asarray(x, float)
    if np.isnan(v).any():
        raise ValueError("x contains NaN")
    x0, x1 = v[:-1], v[1:]
    X = np.column_stack([np.ones(len(x0)), x0])
    (a, b), *_ = np.linalg.lstsq(X, x1, rcond=None)
    e = x1 - (a + b * x0)
    sd = math.sqrt(float(e @ e) / (len(e) - resid_ddof))
    out = {"a": float(a), "b": float(b), "resid_sd": sd, "mean_reverting": bool(0 < b < 1)}
    if not 0 < b < 1:
        return {**out, "kappa": float("nan"), "theta": float("nan"), "sigma": float("nan"), "half_life": float("nan")}
    if method == "exact":
        kappa = -math.log(b) / dt
        sigma = sd * math.sqrt(2 * kappa / (1 - b * b))
    elif method == "euler":
        kappa = (1 - b) / dt
        sigma = sd / math.sqrt(dt)
    else:
        raise ValueError("method must be 'exact' or 'euler'")
    return {**out, "kappa": kappa, "theta": float(a / (1 - b)), "sigma": sigma, "half_life": math.log(2) / kappa}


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
