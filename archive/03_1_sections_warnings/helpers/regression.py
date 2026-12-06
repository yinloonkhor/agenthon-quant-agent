"""Least squares with the standard-error conventions tasks name: classical, White (HC0, HC1) and Newey-West with a
stated lag and an explicit small-sample switch (statsmodels' cov_type="HAC" applies no n / (n - k) factor unless
cov_kwds={"use_correction": True}), plus Newey-West t-statistics of a mean and Fama-MacBeth two-pass regressions.
"""
from __future__ import annotations

import numpy as np
from scipy import stats


def _nw_meat(scores, lags):
    """sum_t s_t s_t' + sum_{l=1..L} (1 - l / (L + 1)) sum_t (s_t s_{t-l}' + s_{t-l} s_t') for scores s_t (rows)."""
    meat = scores.T @ scores
    for lag in range(1, lags + 1):
        w = 1.0 - lag / (lags + 1.0)
        g = scores[lag:].T @ scores[:-lag]
        meat += w * (g + g.T)
    return meat


def ols(y, X, add_constant, cov, lags=None, small_sample=None):
    """OLS of y on X (columns; add_constant=True prepends an intercept) with cov "classical", "hc0", "hc1" or
    "newey_west" (which needs lags and small_sample). classical is s^2 (X'X)^-1 with s^2 = SSR / (n - k); hc1 is
    HC0 * n / (n - k); newey_west uses Bartlett weights 1 - l / (L + 1), l = 1..lags, and small_sample=True
    multiplies by n / (n - k), False does not (False matches statsmodels' HAC default). R^2 is centered when the
    model has an intercept (added, or a constant column of your own). Returns a dict with
    params, se, t, p_normal, p_t (Student-t, n - k dof), resid, r2, adj_r2, n, k, cov."""
    yv = np.asarray(y, float).ravel()
    Xv = np.asarray(X, float)
    if Xv.ndim == 1:
        Xv = Xv[:, None]
    if add_constant:
        Xv = np.column_stack([np.ones(len(Xv)), Xv])
    if np.isnan(yv).any() or np.isnan(Xv).any():
        raise ValueError("y or X contains NaN: drop or fill rows first")
    n, k = Xv.shape
    if n <= k:
        raise ValueError(f"need more observations ({n}) than regressors ({k})")
    xtx_inv = np.linalg.inv(Xv.T @ Xv)
    beta = xtx_inv @ Xv.T @ yv
    resid = yv - Xv @ beta
    ssr = float(resid @ resid)
    if cov == "classical":
        vcov = ssr / (n - k) * xtx_inv
    elif cov in ("hc0", "hc1"):
        scores = Xv * resid[:, None]
        vcov = xtx_inv @ (scores.T @ scores) @ xtx_inv
        if cov == "hc1":
            vcov *= n / (n - k)
    elif cov == "newey_west":
        if lags is None or small_sample is None:
            raise ValueError("newey_west needs lags and small_sample (True multiplies by n / (n - k))")
        vcov = xtx_inv @ _nw_meat(Xv * resid[:, None], int(lags)) @ xtx_inv
        if small_sample:
            vcov *= n / (n - k)
    else:
        raise ValueError("cov must be 'classical', 'hc0', 'hc1' or 'newey_west'")
    se = np.sqrt(np.diag(vcov))
    t = beta / se
    has_intercept = add_constant or bool(np.any((np.ptp(Xv, axis=0) == 0) & (Xv[0] != 0)))
    centered = yv - yv.mean()
    r2 = 1.0 - ssr / float(centered @ centered) if has_intercept else 1.0 - ssr / float(yv @ yv)
    return {"params": beta, "se": se, "t": t, "p_normal": 2 * stats.norm.sf(np.abs(t)),
            "p_t": 2 * stats.t.sf(np.abs(t), n - k), "resid": resid, "r2": r2,
            "adj_r2": 1.0 - (1.0 - r2) * (n - 1 if has_intercept else n) / (n - k), "n": n, "k": k, "cov": vcov}


def newey_west_mean(x, lags, small_sample):
    """Mean of a series with its Newey-West standard error and t-statistic: autocovariances gamma_l = (1/T) sum (x_t -
    mean)(x_{t-l} - mean), S = gamma_0 + 2 sum_l (1 - l/(L+1)) gamma_l, se = sqrt(S / T); small_sample=True multiplies
    the variance by T / (T - 1) (False matches statsmodels' HAC default on a constant). Returns (mean, se, t)."""
    v = np.asarray(x, float).ravel()
    if np.isnan(v).any():
        raise ValueError("x contains NaN")
    T = len(v)
    d = v - v.mean()
    s = float(d @ d) / T
    for lag in range(1, int(lags) + 1):
        s += 2 * (1 - lag / (lags + 1.0)) * float(d[lag:] @ d[:-lag]) / T
    var = s / T * (T / (T - 1) if small_sample else 1.0)
    se = float(np.sqrt(var))
    return float(v.mean()), se, float(v.mean() / se)


def fama_macbeth(frame, y, xs, time, add_constant, min_obs, se, lags=None, small_sample=None):
    """Fama-MacBeth: one cross-sectional OLS per `time` value (periods with fewer than min_obs complete rows, no more
    rows than regressors, or a singular design such as a regressor constant across firms are skipped and listed),
    then the time-series mean of each coefficient with se="classic" (std(ddof=1) / sqrt(T)) or se="newey_west"
    (newey_west_mean with lags and small_sample). Returns a dict with mean, se, t (pandas Series), coefs (one row per
    period) and skipped periods."""
    import pandas as pd

    rows, skipped = {}, []
    for period, g in frame.groupby(time, sort=True):
        g = g[[y, *xs]].dropna()
        if len(g) < min_obs:
            skipped.append(period)
            continue
        Xg = g[list(xs)].to_numpy(float)
        design = np.column_stack([np.ones(len(Xg)), Xg]) if add_constant else Xg
        if len(g) <= design.shape[1] or np.linalg.matrix_rank(design) < design.shape[1]:
            skipped.append(period)
            continue
        fit = ols(g[y], Xg, add_constant, "classical")
        rows[period] = fit["params"]
    names = (["const"] if add_constant else []) + list(xs)
    coefs = pd.DataFrame.from_dict(rows, orient="index", columns=names).sort_index()
    if len(coefs) < 2:
        raise ValueError("fewer than two usable periods")
    mean = coefs.mean()
    if se == "classic":
        err = coefs.std(ddof=1) / np.sqrt(len(coefs))
    elif se == "newey_west":
        if lags is None or small_sample is None:
            raise ValueError("se='newey_west' needs lags and small_sample")
        err = pd.Series({c: newey_west_mean(coefs[c], lags, small_sample)[1] for c in names})
    else:
        raise ValueError("se must be 'classic' or 'newey_west'")
    return {"mean": mean, "se": err, "t": mean / err, "coefs": coefs, "skipped": skipped}
