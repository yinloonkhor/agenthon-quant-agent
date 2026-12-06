"""Volatility estimators from prices, and realized-variance measures from intraday returns.

Every function returns a per-period quantity (per bar, per day, ...); annualize(vol, periods_per_year) scales a
volatility explicitly. Where the literature has variants, the variant is an argument: ddof for sample variances,
alpha in Yang-Zhang's k, and the n/(n-1) scaling of bipower variation. Inputs are 1-D arrays or pandas Series of
positive prices (bars in time order); NaNs are not dropped silently: clean the data first.
"""
from __future__ import annotations

import math

import numpy as np

LN2 = math.log(2.0)


def _arr(x, name):
    a = np.asarray(x, dtype=float)
    if a.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    if np.isnan(a).any():
        raise ValueError(f"{name} contains NaN: clean the data first")
    return a


def annualize(vol, periods_per_year):
    """Scale a per-period volatility to a per-year one: vol * sqrt(periods_per_year)."""
    return vol * math.sqrt(periods_per_year)


def close_to_close(close, ddof=1, log_returns=True):
    """Standard deviation of close-to-close returns (log returns by default)."""
    c = _arr(close, "close")
    r = np.diff(np.log(c)) if log_returns else c[1:] / c[:-1] - 1.0
    return float(np.std(r, ddof=ddof))


def parkinson(high, low):
    """Parkinson (1980): sqrt( mean( ln(H/L)^2 ) / (4 ln 2) )."""
    h, l = _arr(high, "high"), _arr(low, "low")
    return float(math.sqrt(np.mean(np.log(h / l) ** 2) / (4 * LN2)))


def garman_klass(open_, high, low, close):
    """Garman and Klass (1980): sqrt( mean( 0.5 ln(H/L)^2 - (2 ln 2 - 1) ln(C/O)^2 ) ). No overnight term."""
    o, h, l, c = (_arr(x, name) for x, name in ((open_, "open"), (high, "high"), (low, "low"), (close, "close")))
    terms = 0.5 * np.log(h / l) ** 2 - (2 * LN2 - 1) * np.log(c / o) ** 2
    return float(math.sqrt(np.mean(terms)))


def _rs_terms(o, h, l, c):
    return np.log(h / c) * np.log(h / o) + np.log(l / c) * np.log(l / o)


def rogers_satchell(open_, high, low, close):
    """Rogers and Satchell (1991): sqrt( mean( ln(H/C) ln(H/O) + ln(L/C) ln(L/O) ) ). Allows for drift."""
    o, h, l, c = (_arr(x, name) for x, name in ((open_, "open"), (high, "high"), (low, "low"), (close, "close")))
    return float(math.sqrt(np.mean(_rs_terms(o, h, l, c))))


def yang_zhang(open_, high, low, close, alpha=1.34, ddof=1):
    """Yang and Zhang (2000): sigma^2 = var(overnight) + k var(open-to-close) + (1 - k) mean(Rogers-Satchell),
    with k = (alpha - 1) / (alpha + (n + 1) / (n - 1)); alpha = 1.34 gives the usual k = 0.34 / (1.34 + (n+1)/(n-1));
    overnight returns ln(O_t / C_{t-1}) need the previous close, so the first bar is used only for its close and
    n is the number of bars after it."""
    o, h, l, c = (_arr(x, name) for x, name in ((open_, "open"), (high, "high"), (low, "low"), (close, "close")))
    overnight = np.log(o[1:] / c[:-1])
    open_close = np.log(c[1:] / o[1:])
    rs = _rs_terms(o[1:], h[1:], l[1:], c[1:])
    count = len(overnight)
    if count < 2:
        raise ValueError("Yang-Zhang needs at least three bars")
    k = (alpha - 1) / (alpha + (count + 1) / (count - 1))
    var = np.var(overnight, ddof=ddof) + k * np.var(open_close, ddof=ddof) + (1 - k) * np.mean(rs)
    return float(math.sqrt(var))


def realized_variance(returns):
    """Sum of squared (intraday) returns."""
    r = _arr(returns, "returns")
    return float(np.sum(r**2))


def bipower_variation(returns, scale_n_over_n_minus_1=False):
    """Barndorff-Nielsen and Shephard bipower variation: (pi/2) * sum_{i>=2} |r_i| |r_{i-1}|, optionally times
    n / (n - 1) (a common small-sample scaling). Robust to jumps; realized variance minus this estimates the jump part."""
    r = np.abs(_arr(returns, "returns"))
    bv = (math.pi / 2) * float(np.sum(r[1:] * r[:-1]))
    count = len(r)
    return bv * count / (count - 1) if scale_n_over_n_minus_1 else bv


def bandi_russell_noise_variance(returns):
    """Bandi and Russell (2008) estimate of the microstructure-noise variance from the highest-frequency returns:
    omega^2 = realized variance / (2 n)."""
    r = _arr(returns, "returns")
    return realized_variance(r) / (2 * len(r))


def bias_corrected_rv(returns, noise_variance):
    """Realized variance minus the noise bias 2 n omega^2, for returns sampled at the frequency being corrected."""
    r = _arr(returns, "returns")
    return realized_variance(r) - 2 * len(r) * noise_variance
