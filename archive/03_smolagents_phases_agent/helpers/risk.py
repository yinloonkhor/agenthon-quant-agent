"""Value at risk, expected shortfall, EWMA variance and VaR backtests.

VaR and ES are returned as positive loss numbers; alpha is the confidence level (0.99 for 99% VaR). Historical
estimators take the sample the task's formula uses (x_is="losses", positive = loss, or x_is="returns", positive =
gain): numpy's discrete quantile methods are not symmetric, so np.quantile(losses, 0.99, "lower") equals
-np.quantile(returns, 0.01, "higher"), not "lower". Choices that tasks state differently have no default: the
quantile method, the ES tail rule and the EWMA start value and timing.
"""
from __future__ import annotations

import math

import numpy as np
from scipy import stats


def _returns(x, name="returns"):
    a = np.asarray(x, dtype=float)
    if a.ndim != 1 or len(a) == 0:
        raise ValueError(f"{name} must be a non-empty one-dimensional array")
    if np.isnan(a).any():
        raise ValueError(f"{name} contains NaN: clean the data first")
    return a


def _losses(x, x_is):
    a = _returns(x, "sample")
    if x_is == "losses":
        return a
    if x_is == "returns":
        return -a
    raise ValueError("x_is must be 'losses' (positive = loss) or 'returns' (positive = gain)")


def historical_var(x, alpha, method, x_is):
    """Historical VaR exactly as the task writes it: x_is="losses" gives np.quantile(losses, alpha, method) and
    x_is="returns" gives -np.quantile(returns, 1 - alpha, method); for discrete methods the two pick different order
    statistics. method is numpy's: "linear" (default), "lower", "higher", "nearest", "inverted_cdf" (with
    x_is="losses": the smallest x with P(L <= x) >= alpha, also sorted_losses[ceil(alpha n) - 1])."""
    a = _returns(x, "sample")
    if x_is == "losses":
        return float(np.quantile(a, round(alpha, 12), method=method))
    if x_is == "returns":
        level = round(1.0 - alpha, 12)  # 1 - 0.95 is 0.050000000000000044 in floating point: discrete methods would skip a row
        return float(-np.quantile(a, level, method=method))
    raise ValueError("x_is must be 'losses' (positive = loss) or 'returns' (positive = gain)")


def historical_es(x, alpha, x_is, tail, var=None, method=None):
    """Historical ES (positive loss) with tail="worst_k" (mean of the k = ceil(n (1 - alpha)) largest losses),
    "at_or_above_var" (mean of losses >= VaR) or "above_var" (mean of losses > VaR, strictly). For the VaR-based tails
    pass var (a positive loss) or the quantile method to compute it with historical_var(x, alpha, method, x_is)."""
    losses = _losses(x, x_is)
    if tail == "worst_k":
        k = max(1, math.ceil(len(losses) * (1 - alpha) - 1e-12))
        return float(np.mean(np.sort(losses)[-k:]))
    if tail in ("at_or_above_var", "above_var"):
        if var is None:
            if method is None:
                raise ValueError(f"tail={tail!r} needs var or the quantile method used for it")
            var = historical_var(x, alpha, method, x_is)
        chosen = losses[losses >= var] if tail == "at_or_above_var" else losses[losses > var]
        if len(chosen) == 0:
            raise ValueError(f"no loss {'>=' if tail == 'at_or_above_var' else '>'} VaR: the tail is empty")
        return float(np.mean(chosen))
    raise ValueError("tail must be 'worst_k', 'at_or_above_var' or 'above_var'")


def discrete_var_es(values, probs, alpha, es):
    """VaR and ES of a discrete loss distribution (loss values with probabilities, for example from an FFT or a
    rating-migration model): VaR is the smallest loss x with P(L <= x) >= alpha. es is "above_var" (E[L | L > VaR]),
    "at_or_above_var" (E[L | L >= VaR]) or "tail_average" (the coherent (1 - alpha)-tail mean, counting the part of the
    VaR atom that lies in the tail). Returns (VaR, ES). Cumulative probabilities within 1e-12 of alpha count as reached."""
    v = np.asarray(values, dtype=float)
    p = np.asarray(probs, dtype=float)
    if v.shape != p.shape or v.ndim != 1 or len(v) == 0:
        raise ValueError("values and probs must be one-dimensional and the same length")
    if (p < 0).any() or abs(p.sum() - 1.0) > 1e-8:
        raise ValueError(f"probs must be non-negative and sum to 1 (sum = {p.sum()!r})")
    v, inverse = np.unique(v, return_inverse=True)  # merge repeated loss values into one atom each
    p = np.bincount(inverse.ravel(), weights=p, minlength=len(v))
    cdf = np.cumsum(p)
    i = int(np.argmax(cdf >= alpha - 1e-12))
    var = float(v[i])
    above = v > var
    if es == "above_var":
        mass = p[above].sum()
        if mass <= 0:
            raise ValueError("no probability mass above VaR")
        return var, float((v[above] * p[above]).sum() / mass)
    if es == "at_or_above_var":
        sel = v >= var
        return var, float((v[sel] * p[sel]).sum() / p[sel].sum())
    if es == "tail_average":
        return var, float(((v[above] * p[above]).sum() + var * (cdf[i] - alpha)) / (1 - alpha))
    raise ValueError("es must be 'above_var', 'at_or_above_var' or 'tail_average'")


def normal_var_es(mu, sigma, alpha):
    """Parametric normal VaR and ES (positive = loss) of RETURNS with mean mu and standard deviation sigma, so VaR =
    -mu + sigma z (for a sample of losses pass mu = -mean(losses)): (VaR, ES)."""
    z = stats.norm.ppf(alpha)
    return float(-mu + sigma * z), float(-mu + sigma * stats.norm.pdf(z) / (1 - alpha))


def student_t_var_es(mu, scale, df, alpha):
    """Parametric Student-t VaR and ES (positive = loss) of RETURNS following a location-scale t (location mu, scale,
    degrees of freedom df > 1), so VaR = -mu + scale t_alpha (for a sample of losses pass mu = -location of the
    losses). The scale is not the standard deviation: that is scale * sqrt(df / (df - 2)). Returns (VaR, ES)."""
    if df <= 1:
        raise ValueError("ES needs df > 1")
    t_a = stats.t.ppf(alpha, df)
    var = -mu + scale * t_a
    es = -mu + scale * stats.t.pdf(t_a, df) / (1 - alpha) * (df + t_a**2) / (df - 1)
    return float(var), float(es)


def ewma_variance(returns, lam, init, timing, demean=False):
    """RiskMetrics EWMA variance v_{t+1} = lam * v_t + (1 - lam) * r_t^2 with v_0 = init. timing="ex_ante" returns n + 1
    values where out[t] uses returns before t (out[-1] forecasts the next period); timing="ex_post" returns n values
    where out[t] already includes r_t (sigma^2[t] in tasks that update with today's return).
    init is "first_square" (r_0^2), "sample" (the sample variance of all returns, ddof=1) or a number. With
    demean=True the sample mean is removed first."""
    if timing not in ("ex_ante", "ex_post"):
        raise ValueError("timing must be 'ex_ante' (out[t] uses returns before t) or 'ex_post' (out[t] includes r_t)")
    r = _returns(returns)
    if demean:
        r = r - r.mean()
    if isinstance(init, str) and init not in ("first_square", "sample"):
        raise ValueError("init must be 'first_square', 'sample' or a number")
    if isinstance(init, np.generic):
        init = init.item()  # numpy scalars count as numbers
    if init == "first_square":
        start = r[0] ** 2
    elif init == "sample":
        start = float(np.var(r, ddof=1))
    elif isinstance(init, (int, float)):
        start = float(init)
    else:
        raise ValueError("init must be 'first_square', 'sample' or a number")
    out = np.empty(len(r) + 1)
    out[0] = start
    for t, x in enumerate(r):
        out[t + 1] = lam * out[t] + (1 - lam) * x * x
    return out if timing == "ex_ante" else out[1:]


def _xlogy(x, y):
    return 0.0 if x == 0 else x * math.log(y)


def kupiec_pof(n_obs, n_exceed, p):
    """Kupiec (1995) proportion-of-failures test: likelihood ratio (chi-squared, 1 dof) and p-value, for n_exceed
    VaR exceedances in n_obs days against the expected rate p (0.01 for a 99% VaR). Returns (LR, p_value)."""
    n, x = int(n_obs), int(n_exceed)
    if not 0 <= x <= n or n == 0:
        raise ValueError("need 0 <= n_exceed <= n_obs and n_obs > 0")
    phat = x / n
    lr = -2 * (_xlogy(n - x, 1 - p) + _xlogy(x, p) - _xlogy(n - x, 1 - phat) - _xlogy(x, phat))
    return float(lr), float(stats.chi2.sf(lr, 1))


def christoffersen(exceedances, p):
    """Christoffersen (1998) tests on a 0/1 exceedance sequence: returns a dict with LR_pof, LR_ind (independence,
    1 dof), LR_cc = LR_pof + LR_ind (conditional coverage, 2 dof) and their p-values."""
    e = np.asarray(exceedances, dtype=int)
    if e.ndim != 1 or not set(np.unique(e)) <= {0, 1}:
        raise ValueError("exceedances must be a one-dimensional 0/1 sequence")
    prev, cur = e[:-1], e[1:]
    n00 = int(np.sum((prev == 0) & (cur == 0)))
    n01 = int(np.sum((prev == 0) & (cur == 1)))
    n10 = int(np.sum((prev == 1) & (cur == 0)))
    n11 = int(np.sum((prev == 1) & (cur == 1)))
    pi01 = n01 / (n00 + n01) if n00 + n01 else 0.0
    pi11 = n11 / (n10 + n11) if n10 + n11 else 0.0
    pi = (n01 + n11) / (n00 + n01 + n10 + n11)
    lr_ind = -2 * (_xlogy(n00 + n10, 1 - pi) + _xlogy(n01 + n11, pi)
                   - _xlogy(n00, 1 - pi01) - _xlogy(n01, pi01) - _xlogy(n10, 1 - pi11) - _xlogy(n11, pi11))
    lr_pof, p_pof = kupiec_pof(len(e), int(e.sum()), p)
    lr_cc = lr_pof + lr_ind
    return {"LR_pof": lr_pof, "p_pof": p_pof, "LR_ind": float(lr_ind), "p_ind": float(stats.chi2.sf(lr_ind, 1)),
            "LR_cc": float(lr_cc), "p_cc": float(stats.chi2.sf(lr_cc, 2)),
            "counts": {"n00": n00, "n01": n01, "n10": n10, "n11": n11}}


def kde_var_es(x, alpha, x_is, bw_method):
    """VaR and ES of a Gaussian kernel density (scipy.stats.gaussian_kde with bw_method, for example "silverman") fitted to
    the losses: VaR solves the exact KDE CDF (the average of the kernels' normal CDFs) = alpha, and ES is the integral
    of x * kde(x) from VaR to infinity divided by (1 - alpha), in closed form. Returns (VaR, ES, bandwidth h)."""
    losses = _losses(x, x_is)
    kde = stats.gaussian_kde(losses, bw_method=bw_method)
    h = math.sqrt(float(kde.covariance[0, 0]))
    cdf = lambda v: float(stats.norm.cdf((v - losses) / h).mean()) - alpha  # noqa: E731
    from scipy.optimize import brentq

    var = brentq(cdf, losses.min() - 12 * h, losses.max() + 12 * h, xtol=1e-14, rtol=1e-14, maxiter=500)
    z = (var - losses) / h
    tail = losses * stats.norm.sf(z) + h * stats.norm.pdf(z)  # each kernel's integral of x * pdf over [VaR, inf)
    return float(var), float(tail.mean() / (1 - alpha)), h


def es_contributions(loss_matrix, alpha, tail, var=None, method=None):
    """Euler (component) ES of a portfolio from scenarios: loss_matrix is n_scenarios x n_positions (positive =
    loss); the tail scenarios are chosen on the portfolio loss (row sums) with historical_es's tail rule ("worst_k",
    "at_or_above_var", "above_var"), and each position's contribution is its mean loss over those scenarios. The
    contributions add up to the portfolio ES. With "worst_k", scenarios tied at the cut-off are taken in row order,
    earliest first. Returns (portfolio_es, contributions)."""
    L = np.asarray(loss_matrix, float)
    if L.ndim != 2 or np.isnan(L).any():
        raise ValueError("loss_matrix must be a NaN-free n_scenarios x n_positions array")
    total = L.sum(axis=1)
    if tail == "worst_k":
        k = max(1, math.ceil(len(total) * (1 - alpha) - 1e-12))
        rows = np.argsort(-total, kind="stable")[:k]  # largest losses; ties keep row order
    elif tail in ("at_or_above_var", "above_var"):
        if var is None:
            if method is None:
                raise ValueError(f"tail={tail!r} needs var or the quantile method used for it")
            var = historical_var(total, alpha, method, "losses")
        rows = np.flatnonzero(total >= var if tail == "at_or_above_var" else total > var)
        if len(rows) == 0:
            raise ValueError("the tail is empty")
    else:
        raise ValueError("tail must be 'worst_k', 'at_or_above_var' or 'above_var'")
    contrib = L[rows].mean(axis=0)
    return float(total[rows].mean()), contrib


def vasicek_conditional_pd(pd, rho, z):
    """Default probability given the systematic factor z in the one-factor Gaussian (Vasicek) model:
    N((N^-1(pd) - sqrt(rho) z) / sqrt(1 - rho)); low z is a bad state (vectorized)."""
    z = np.asarray(z, float)
    out = stats.norm.cdf((stats.norm.ppf(pd) - math.sqrt(rho) * z) / math.sqrt(1 - rho))
    return out if out.ndim else float(out)


def vasicek_quantile_pd(pd, rho, alpha):
    """The alpha-quantile of the default rate in the Vasicek model (the Basel IRB worst-case PD):
    N((N^-1(pd) + sqrt(rho) N^-1(alpha)) / sqrt(1 - rho)), which is vasicek_conditional_pd at z = -N^-1(alpha)."""
    return float(stats.norm.cdf((stats.norm.ppf(pd) + math.sqrt(rho) * stats.norm.ppf(alpha)) / math.sqrt(1 - rho)))


def gpd_var_es(threshold, xi, beta, n_total, n_exceed, alpha):
    """Peaks-over-threshold VaR and ES of losses (positive = loss) with a generalized Pareto tail above `threshold`
    (shape xi < 1, scale beta) fitted to n_exceed of n_total observations (McNeil and Frey 2000). Returns (VaR, ES).
    Fit xi and beta separately, for example scipy.stats.genpareto.fit(excesses, floc=0) -> (xi, 0, beta)."""
    if xi >= 1:
        raise ValueError("ES is infinite for xi >= 1")
    tail_ratio = n_total / n_exceed * (1 - alpha)
    if abs(xi) < 1e-12:
        var = threshold - beta * math.log(tail_ratio)
    else:
        var = threshold + beta / xi * (tail_ratio ** (-xi) - 1)
    es = var / (1 - xi) + (beta - xi * threshold) / (1 - xi)
    return float(var), float(es)
