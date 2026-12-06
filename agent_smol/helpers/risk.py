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


def normal_var_es(mu, sigma, alpha, space="returns"):
    """Parametric normal VaR and ES (positive losses) from the mean mu and standard deviation sigma of returns
    (space="returns": VaR = -mu + z sigma) or of losses (space="losses": VaR = mu + z sigma). Returns (VaR, ES)."""
    z = stats.norm.ppf(alpha)
    m = _loss_mean(mu, space)
    return float(m + sigma * z), float(m + sigma * stats.norm.pdf(z) / (1 - alpha))


def _loss_mean(mu, space):
    if space == "returns":
        return -mu
    if space == "losses":
        return mu
    raise ValueError("space must be 'returns' (mu, sigma of returns) or 'losses' (of losses = -returns)")


def student_t_var_es(mu, scale, df, alpha, space="returns"):
    """Parametric Student-t VaR and ES (positive losses) for a location-scale t fitted to returns (space="returns")
    or to losses (space="losses"), location mu, degrees of freedom df > 1 (scale is not the standard deviation,
    which is scale * sqrt(df / (df - 2))). Returns (VaR, ES)."""
    if df <= 1:
        raise ValueError("ES needs df > 1")
    t_a = stats.t.ppf(alpha, df)
    var = _loss_mean(mu, space) + scale * t_a
    es = _loss_mean(mu, space) + scale * stats.t.pdf(t_a, df) / (1 - alpha) * (df + t_a**2) / (df - 1)
    return float(var), float(es)


def ewma_variance(returns, lam, init, timing, demean=False):
    """RiskMetrics EWMA variance v_{t+1} = lam * v_t + (1 - lam) * r_t^2 with v_0 = init. timing="ex_ante" returns n + 1
    values where out[t] uses returns before t (out[-1] forecasts the next period); timing="ex_post" returns n values
    where out[t] already includes r_t (sigma^2[t] in tasks that update with today's return).
    init is "first_square" (r_0^2), "sample" (the sample variance of all returns, ddof=1) or a number. With
    demean=True the sample mean is removed first. A task's smoothing alpha (for example alpha = 2/(n+1)) corresponds
    to lam = 1 - alpha."""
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


def ewma_covariance(returns, lam, init, timing, demean=False):
    """Multivariate RiskMetrics EWMA covariance S_{t+1} = lam * S_t + (1 - lam) * r_t r_t' with S_0 = init, on an
    n x N array of returns (rows are dates, columns assets). Returns an array of shape (n + 1, N, N) for
    timing="ex_ante" (out[t] uses returns before t) or (n, N, N) for timing="ex_post" (out[t] includes r_t). init is
    "first_outer" (r_0 r_0'), "sample" (np.cov of all returns, ddof=1) or an N x N matrix; demean=True removes each
    column's sample mean first. Each diagonal equals ewma_variance of that column (init "first_square" or "sample").
    A task's estimation window of N days: pass returns[-N:] (first_outer then seeds on the window's first row)."""
    if timing not in ("ex_ante", "ex_post"):
        raise ValueError("timing must be 'ex_ante' (out[t] uses returns before t) or 'ex_post' (out[t] includes r_t)")
    r = np.asarray(returns, dtype=float)
    if r.ndim == 1:
        r = r[:, None]
    if r.ndim != 2 or len(r) == 0:
        raise ValueError("returns must be a non-empty n_dates x n_assets array")
    if np.isnan(r).any():
        raise ValueError("returns contain NaN: clean the data first")
    if demean:
        r = r - r.mean(axis=0)
    n_assets = r.shape[1]
    if isinstance(init, str):
        if init == "first_outer":
            start = np.outer(r[0], r[0])
        elif init == "sample":
            if len(r) < 2:
                raise ValueError("init='sample' needs at least two dates")
            start = np.atleast_2d(np.cov(r, rowvar=False, ddof=1))
        else:
            raise ValueError("init must be 'first_outer', 'sample' or an N x N matrix")
    else:
        start = np.asarray(init, dtype=float)
        if start.shape != (n_assets, n_assets):
            raise ValueError(f"init matrix must be {n_assets} x {n_assets}, got shape {start.shape}")
    out = np.empty((len(r) + 1, n_assets, n_assets))
    out[0] = start
    for t, x in enumerate(r):
        out[t + 1] = lam * out[t] + (1 - lam) * np.outer(x, x)
    return out if timing == "ex_ante" else out[1:]


def euler_vol_contributions(w, cov):
    """Euler decomposition of portfolio volatility sigma = sqrt(w' C w) for weights w and covariance matrix C (same
    period as C). Returns a dict with "vol" (sigma), "marginal" (C w / sigma), "component" (w * marginal, summing to
    sigma) and "percent" (component / sigma, summing to 1)."""
    w = np.asarray(w, dtype=float)
    c = np.asarray(cov, dtype=float)
    if w.ndim != 1 or c.shape != (len(w), len(w)):
        raise ValueError(f"w must be one-dimensional and cov {len(w)} x {len(w)} (got {w.shape} and {c.shape})")
    if np.isnan(w).any() or np.isnan(c).any():
        raise ValueError("w or cov contains NaN")
    cw = c @ w
    var = float(w @ cw)
    if var <= 0:
        raise ValueError(f"portfolio variance w' C w = {var!r} is not positive: contributions are undefined")
    vol = math.sqrt(var)
    marginal = cw / vol
    component = w * marginal
    return {"vol": vol, "marginal": marginal, "component": component, "percent": component / vol}


def age_weights(n, lam):
    """Age weights for weighted historical simulation (Boudoukh, Richardson and Whitelaw 1998): the observation i
    periods old (i = 1 newest) gets lam^(i-1) (1 - lam) / (1 - lam^n). Returns n weights summing to 1 in
    chronological order (oldest first, newest last, aligned with a returns array); lam = 1 gives equal weights 1/n."""
    n = int(n)
    if n < 1:
        raise ValueError("n must be at least 1")
    if not 0 < lam <= 1:
        raise ValueError("lam must be in (0, 1]")
    if lam == 1:
        return np.full(n, 1.0 / n)
    age = np.arange(n - 1, -1, -1)  # 0 for the newest (last) observation
    return lam**age * (1 - lam) / (1 - lam**n)


def weighted_var_es(losses, weights, alpha, es_rule="at_or_above_var"):
    """Weighted historical VaR and ES of losses (positive = loss) with one weight per observation (for example
    age_weights): sort the losses, cumulate the normalized weights, and VaR is the first loss where the cumulative
    weight reaches alpha (within 1e-12). Returns (VaR, ES). es_rule is "at_or_above_var" (weighted mean of losses >=
    VaR), "above_var" (losses > VaR) or "tail_average" (the coherent (1 - alpha)-tail mean, as discrete_var_es). With
    equal weights VaR is historical_var(losses, alpha, "inverted_cdf", "losses")."""
    lo = _returns(losses, "losses")
    w = np.asarray(weights, dtype=float)
    if w.shape != lo.shape:
        raise ValueError(f"weights must match losses in length ({w.shape} vs {lo.shape})")
    if np.isnan(w).any() or (w < 0).any() or w.sum() <= 0:
        raise ValueError("weights must be non-negative, NaN-free and have a positive sum")
    return discrete_var_es(lo, w / w.sum(), alpha, es_rule)


def hill_estimator(x, k, tail="upper"):
    """Hill (1975) tail-index estimate xi = mean(log X_(i), i = 1..k) - log X_(k+1) on the k largest observations
    (descending order statistics X_(1) >= X_(2) >= ...), with tail="lower" applied to -x. Returns (xi, se) with
    se = xi / sqrt(k); the tail index alpha is 1 / xi. The k + 1 largest values must be positive."""
    a = _returns(x, "x")
    if tail == "lower":
        a = -a
    elif tail != "upper":
        raise ValueError("tail must be 'upper' (largest values) or 'lower' (most negative values, via -x)")
    k = int(k)
    if not 1 <= k < len(a):
        raise ValueError(f"need 1 <= k < len(x) = {len(a)} (k + 1 order statistics are used)")
    top = np.sort(a)[::-1][: k + 1]
    if top[k] <= 0:
        raise ValueError("the k + 1 largest observations must be positive: lower k or use losses above zero")
    xi = float(np.mean(np.log(top[:k])) - math.log(top[k]))
    return xi, xi / math.sqrt(k)


def _gpd_loglik(xi, beta, y):
    if beta <= 0:
        return -math.inf
    z = xi * y / beta
    if np.any(z <= -1):
        return -math.inf
    if abs(xi) < 1e-10:
        return float(-len(y) * math.log(beta) - y.sum() / beta)
    return float(-len(y) * math.log(beta) - (1 + 1 / xi) * np.log1p(z).sum())


def gpd_fit(excesses):
    """Maximum-likelihood fit of a generalized Pareto distribution (location 0, shape xi, scale beta) to threshold
    excesses y > 0, with standard errors from the inverse observed information (central-difference Hessian of the
    log-likelihood at the optimum; reliable for xi > -0.5). Returns a dict with "xi", "beta", "se_xi", "se_beta",
    "cov" (2 x 2, order xi, beta), "loglik" and "n". Same parametrization as scipy.stats.genpareto(xi, 0, beta).
    Inside a loop over many windows, where only xi and beta are needed, scipy.stats.genpareto.fit(y, floc=0) is
    faster; use this function for a single fit that needs standard errors."""
    from scipy import optimize

    y = _returns(excesses, "excesses")
    if (y < 0).any():
        raise ValueError("excesses must be non-negative (losses minus the threshold, for losses above it)")
    if len(y) < 3:
        raise ValueError("need at least three excesses")
    m, v = float(y.mean()), float(y.var(ddof=1))
    if m <= 0:
        raise ValueError("excesses are all zero")
    xi0 = 0.5 * (1 - m * m / v) if v > 0 else 0.0  # method of moments
    beta0 = 0.5 * m * (m * m / v + 1) if v > 0 else m

    def nll(p):
        val = _gpd_loglik(p[0], math.exp(p[1]), y)
        return 1e300 if not np.isfinite(val) else -val

    best = None
    starts = [(xi0, math.log(beta0)), (0.1, math.log(m)), (-0.1, math.log(m))]
    try:  # 4_16: scipy's fit as the first start; one refinement from it is usually enough
        from scipy import stats
        c, _, scale = stats.genpareto.fit(y, floc=0)
        if np.isfinite(c) and scale > 0:
            starts.insert(0, (float(c), math.log(float(scale))))
    except Exception:
        pass
    for k, start in enumerate(starts):
        if not np.isfinite(_gpd_loglik(start[0], math.exp(start[1]), y)):
            continue
        res = optimize.minimize(nll, start, method="Nelder-Mead",
                                options={"xatol": 1e-12, "fatol": 1e-14, "maxiter": 20000, "maxfev": 40000})
        if best is None or res.fun < best.fun:
            best = res
        if k == 0 and len(starts) == 4 and res.success:
            break  # refined from scipy's fit: the other starts are not needed
    if best is None:
        raise ValueError("no feasible starting point for the GPD likelihood")
    xi, beta = float(best.x[0]), float(math.exp(best.x[1]))
    hess = np.empty((2, 2))
    h = np.array([1e-4 * max(1.0, abs(xi)), 1e-4 * beta])
    f = lambda a, b: _gpd_loglik(a, b, y)  # noqa: E731
    p0 = np.array([xi, beta])
    for i in range(2):
        for j in range(2):
            ei, ej = np.eye(2)[i] * h[i], np.eye(2)[j] * h[j]
            hess[i, j] = (f(*(p0 + ei + ej)) - f(*(p0 + ei - ej)) - f(*(p0 - ei + ej)) + f(*(p0 - ei - ej))) / (
                4 * h[i] * h[j])
    if not np.isfinite(hess).all():
        raise ValueError("the log-likelihood Hessian is not finite at the optimum (xi near its boundary)")
    cov = np.linalg.inv(-hess)
    se = np.sqrt(np.diag(cov)) if (np.diag(cov) > 0).all() else np.full(2, np.nan)
    return {"xi": xi, "beta": beta, "se_xi": float(se[0]), "se_beta": float(se[1]), "cov": cov,
            "loglik": _gpd_loglik(xi, beta, y), "n": len(y)}


def _xlogy(x, y):
    return 0.0 if x == 0 else x * math.log(y)


def _check_rate(p):
    """4_13: the backtests take the exceedance rate, not the confidence level (two runs passed 0.99 for a 99% VaR)."""
    if not 0 < float(p) < 0.5:
        raise ValueError(f"p is the expected exceedance rate 1 - confidence (0.01 for a 99% VaR), not the confidence "
                         f"level; got {p}")


def kupiec_pof(n_obs, n_exceed, p):
    """Kupiec (1995) proportion-of-failures test: likelihood ratio (chi-squared, 1 dof) and p-value, for n_exceed
    VaR exceedances in n_obs days against the expected rate p (0.01 for a 99% VaR). Returns (LR, p_value)."""
    n, x = int(n_obs), int(n_exceed)
    if not 0 <= x <= n or n == 0:
        raise ValueError("need 0 <= n_exceed <= n_obs and n_obs > 0")
    _check_rate(p)
    phat = x / n
    lr = -2 * (_xlogy(n - x, 1 - p) + _xlogy(x, p) - _xlogy(n - x, 1 - phat) - _xlogy(x, phat))
    return float(lr), float(stats.chi2.sf(lr, 1))


def christoffersen(exceedances, p):
    """Christoffersen (1998) tests on a 0/1 exceedance sequence: returns a dict with LR_pof, LR_ind (independence,
    1 dof), LR_cc = LR_pof + LR_ind (conditional coverage, 2 dof) and their p-values."""
    e = np.asarray(exceedances, dtype=int)
    if e.ndim != 1 or not set(np.unique(e)) <= {0, 1}:
        raise ValueError("exceedances must be a one-dimensional 0/1 sequence")
    _check_rate(p)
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
    N((N^-1(pd) + sqrt(rho) N^-1(alpha)) / sqrt(1 - rho)), which is vasicek_conditional_pd at z = -N^-1(alpha).
    Scalar pd only; per-obligor arrays: norm.cdf((norm.ppf(p_def) + np.sqrt(rho) * norm.ppf(alpha)) / np.sqrt(1 - rho))."""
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


def compound_poisson_fft(lam, sev_cdf, n=2**16, q=0.9999, h=None, max_doublings=30):
    """Aggregate loss S = X_1 + ... + X_N, N ~ Poisson(lam), on the lattice k h by FFT, sized so the tail fits.
    Severity masses by rounding (CDF differences at (k +- 0.5) h; mass beyond the grid goes in the last cell), the
    grid padded to 2n cells against wrap-around, and h doubled until the q-quantile of S lies in the first half of
    the n cells. sev_cdf is a vectorized severity CDF (e.g. scipy.stats.gamma(2, scale=1000).cdf). Nothing is
    renormalised. Returns dict(h, x (n points k h), pmf (n masses), cdf, lost_mass (aggregate mass beyond n h));
    VaR and ES then come from helpers.risk.discrete_var_es(x, pmf / pmf.sum(), alpha, es) or from the cdf."""
    if h is None:
        x = 1.0
        while float(sev_cdf(x)) < 0.999 and x < 1e15:
            x *= 2.0
        h = max((lam + 10.0 * math.sqrt(lam) + 10.0) * x / n, 1e-12)
    m = 2 * n
    for _ in range(max_doublings):
        edges = (np.arange(m + 1) - 0.5) * h
        edges[0] = 0.0
        sev = np.diff(np.asarray(sev_cdf(edges), dtype=float))
        sev[0] += float(sev_cdf(0.0))
        sev[-1] += max(0.0, 1.0 - float(sev_cdf(edges[-1])))
        agg = np.real(np.fft.ifft(np.exp(lam * (np.fft.fft(sev) - 1.0))))
        agg = np.clip(agg, 0.0, None)
        cdf = np.cumsum(agg)
        k = int(np.searchsorted(cdf, q))
        if k < n // 2:
            pmf = agg[:n]
            return {"h": h, "x": np.arange(n) * h, "pmf": pmf, "cdf": np.cumsum(pmf),
                    "lost_mass": float(max(0.0, 1.0 - pmf.sum()))}
        h *= 2.0
    raise ValueError("the q-quantile did not fit the grid; raise n or max_doublings")


def generator_from_transition(P, absorbing=None):
    """Continuous-time generator from a one-period transition matrix P: Q = real(logm(P)); negative off-diagonals -> 0; diagonal = -(sum of the row's off-diagonals);
    absorbing rows (P_ii == 1, or the indices given) -> 0. Rows sum to 0 by construction (the diagonal leaves itself out of its row sum). Returns (Q, max|expm(Q) - P|)."""
    import scipy.linalg as sl

    P = np.asarray(P, float)
    Q = np.real(sl.logm(P))
    n = len(P)
    off = ~np.eye(n, dtype=bool)
    Q[off & (Q < 0)] = 0.0
    np.fill_diagonal(Q, 0.0)
    np.fill_diagonal(Q, -Q.sum(axis=1))
    rows = set(np.where(np.isclose(np.diag(P), 1.0))[0]) | set(absorbing or [])
    for i in rows:
        Q[i, :] = 0.0
    return Q, float(np.abs(sl.expm(Q) - P).max())
