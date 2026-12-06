"""GARCH(1,1) in the units of the series given (decimal returns give decimal-squared omega), with the variance start
value as an explicit argument. The arch package is also available; it starts the recursion from its own backcast
and reports omega in percent squared when it rescales (res.scale = 100).

Model: eps_t = r_t - mu, sigma2_t = omega + alpha eps_{t-1}^2 + beta sigma2_{t-1}, sigma2_0 = init.
"""
from __future__ import annotations

import math

import numpy as np
from scipy import optimize, signal, special

INITS = ("unconditional", "sample_ddof0", "sample_ddof1", "first_square")


def _start(eps, omega, alpha, beta, init):
    if isinstance(init, (int, float)) and not isinstance(init, bool):
        return float(init)
    if init == "unconditional":
        return omega / (1.0 - alpha - beta)
    if init == "sample_ddof0":
        return float(np.var(eps, ddof=0))
    if init == "sample_ddof1":
        return float(np.var(eps, ddof=1))
    if init == "first_square":
        return float(eps[0] ** 2)
    raise ValueError(f"init must be one of {INITS} or a number")


def garch11_variance(returns, omega, alpha, beta, init, mu=0.0):
    """Conditional variances of a GARCH(1,1): returns n + 1 values, out[t] = sigma2_t made with returns before t
    (out[0] = init, out[-1] = the forecast for the next period). init is "unconditional" (omega / (1 - alpha - beta)),
    "sample_ddof0", "sample_ddof1" (variance of r - mu), "first_square" ((r_0 - mu)^2) or a number."""
    eps = np.asarray(returns, float) - mu
    if np.isnan(eps).any():
        raise ValueError("returns contain NaN")
    out = np.empty(len(eps) + 1)
    out[0] = _start(eps, omega, alpha, beta, init)
    # out[t+1] = beta out[t] + (omega + alpha eps_t^2): a first-order linear filter started at out[0]
    out[1:] = signal.lfilter([1.0], [1.0, -beta], omega + alpha * eps**2, zi=[beta * out[0]])[0]
    return out


def _loglik(eps, sigma2, dist, nu):
    if dist == "normal":
        return float(-0.5 * np.sum(np.log(2 * np.pi) + np.log(sigma2) + eps**2 / sigma2))
    c = special.gammaln((nu + 1) / 2) - special.gammaln(nu / 2) - 0.5 * np.log(np.pi * (nu - 2))
    return float(np.sum(c - 0.5 * np.log(sigma2) - (nu + 1) / 2 * np.log1p(eps**2 / (sigma2 * (nu - 2)))))


def garch11_loglik(returns, omega, alpha, beta, init, mu=0.0, dist="normal", nu=None):
    """Log-likelihood of returns under GARCH(1,1) with the given parameters and start value, for dist="normal" or
    "t" (Student-t standardized to unit variance, nu > 2 degrees of freedom), summed over all n observations."""
    eps = np.asarray(returns, float) - mu
    sigma2 = garch11_variance(returns, omega, alpha, beta, init, mu)[:-1]
    if dist == "t" and (nu is None or nu <= 2):
        raise ValueError("dist='t' needs nu > 2")
    if dist not in ("normal", "t"):
        raise ValueError("dist must be 'normal' or 't'")
    return _loglik(eps, sigma2, dist, nu)


def garch11_fit(returns, mean, init, dist="normal"):
    """Maximum-likelihood GARCH(1,1) with mean "zero" or "constant" (mu estimated), the stated variance start value
    (see garch11_variance; "unconditional" ties it to the parameters), dist "normal" or "t". Fitted on internally
    rescaled data, which is exact, and reported in the input's units. Returns a dict with omega, alpha, beta, mu,
    nu (t only), loglik, persistence, long_run_variance, sigma2 (n + 1 values) and success."""
    r = np.asarray(returns, float)
    if np.isnan(r).any():
        raise ValueError("returns contain NaN")
    if mean not in ("zero", "constant"):
        raise ValueError("mean must be 'zero' or 'constant'")
    if dist not in ("normal", "t"):
        raise ValueError("dist must be 'normal' or 't'")
    if not (init in INITS or (isinstance(init, (int, float)) and not isinstance(init, bool))):
        raise ValueError(f"init must be one of {INITS} or a number")
    scale = 1.0 / float(np.std(r))
    x = r * scale
    init_x = init * scale**2 if isinstance(init, (int, float)) and not isinstance(init, str) else init

    def unpack(p):
        omega, alpha, beta = p[0], p[1], p[2]
        mu = p[3] if mean == "constant" else 0.0
        nu = p[-1] if dist == "t" else None
        return omega, alpha, beta, mu, nu

    def nll(p):
        omega, alpha, beta, mu, nu = unpack(p)
        if omega <= 0 or alpha < 0 or beta < 0 or alpha + beta >= 1 or (nu is not None and nu <= 2.0001):
            return 1e12
        eps = x - mu
        s2 = garch11_variance(x, omega, alpha, beta, init_x, mu)[:-1]
        if np.any(s2 <= 0) or not np.all(np.isfinite(s2)):
            return 1e12
        return -_loglik(eps, s2, dist, nu)

    best = None
    for a0, b0 in ((0.05, 0.90), (0.10, 0.80), (0.03, 0.95), (0.20, 0.50)):
        p0 = [1.0 - a0 - b0, a0, b0] + ([float(x.mean())] if mean == "constant" else []) + ([8.0] if dist == "t" else [])
        res = optimize.minimize(nll, p0, method="Nelder-Mead",
                                options={"xatol": 1e-10, "fatol": 1e-12, "maxiter": 20000, "maxfev": 40000})
        res = optimize.minimize(nll, res.x, method="Nelder-Mead",
                                options={"xatol": 1e-12, "fatol": 1e-13, "maxiter": 20000, "maxfev": 40000})
        if best is None or res.fun < best.fun:
            best = res
    omega, alpha, beta, mu, nu = unpack(best.x)
    omega_r, mu_r = omega / scale**2, mu / scale
    out = {"omega": omega_r, "alpha": alpha, "beta": beta, "mu": mu_r, "nu": nu,
           "loglik": -best.fun + len(r) * math.log(scale),  # x = scale r: log sigma2_x = log sigma2_r + 2 log scale
           "persistence": alpha + beta, "long_run_variance": omega_r / (1 - alpha - beta),
           "sigma2": garch11_variance(r, omega_r, alpha, beta, init, mu_r),
           "success": bool(best.success and best.fun < 1e11)}  # the optimizer converged inside the valid region
    return out


def garch11_forecast(sigma2_next, omega, alpha, beta, horizon):
    """Variance forecasts for 1..horizon periods ahead from the one-step forecast sigma2_next:
    V + (alpha + beta)^(h-1) (sigma2_next - V), V = omega / (1 - alpha - beta). Sum them for a multi-period variance."""
    persistence = alpha + beta
    long_run = omega / (1.0 - persistence)
    h = np.arange(1, int(horizon) + 1)
    return long_run + persistence ** (h - 1) * (sigma2_next - long_run)
