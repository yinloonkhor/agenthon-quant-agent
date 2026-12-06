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


def ols_named(y, X, add_const=True):
    """OLS with every coefficient named so the intercept and the slopes are never swapped; alpha is the intercept
    (None when add_const=False) and betas maps each regressor name (DataFrame columns, a Series name, dict keys, else
    "x" or "x1", "x2", ...) to its slope. Returns {"alpha": float, "betas": {name: float}, "r2": float, "n": int};
    use ols for standard errors (its params are an array ordered [const, X columns...])."""
    if isinstance(X, dict):
        names = [str(k) for k in X]
        X = np.column_stack([np.asarray(v, float).ravel() for v in X.values()])
    elif hasattr(X, "columns"):
        names = [str(c) for c in X.columns]
    elif hasattr(X, "name") and getattr(X, "ndim", 2) == 1:
        names = [str(X.name) if X.name is not None else "x"]
    else:
        arr = np.asarray(X, float)
        names = ["x"] if arr.ndim == 1 else [f"x{i + 1}" for i in range(arr.shape[1])]
    y_index, x_index = getattr(y, "index", None), getattr(X, "index", None)
    if y_index is not None and x_index is not None and not y_index.equals(x_index):
        raise ValueError("y and X have different indexes: align them first (for example X.loc[y.index])")
    fit = ols(y, X, add_const, "classical")
    params = [float(v) for v in fit["params"]]
    alpha = params.pop(0) if add_const else None
    if len(params) != len(names):
        raise ValueError(f"{len(params)} slopes for {len(names)} names")
    return {"alpha": alpha, "betas": dict(zip(names, params)), "r2": float(fit["r2"]), "n": int(fit["n"])}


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
    period) and skipped periods. It does not z-score: a stated standardization convention means z-scoring xs within
    each period on the complete-case rows first."""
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


def pca(X, standardize=False, ddof=1, n_components=None, sign_rule="largest_positive"):
    """Principal components of the columns of X (rows are observations) by eigen-decomposition of the covariance
    matrix (divisor n - ddof), or of the correlation matrix when standardize=True, eigenvalues sorted descending;
    sign_rule "largest_positive", "sum_positive" or ("corr_with_col", j); sklearn's StandardScaler uses ddof=0 and
    its PCA divides by n - 1, so standardized sklearn eigenvalues are n / (n - 1) times the correlation ones.
    Each eigenvector's sign is fixed by sign_rule: "largest_positive" (its largest-|.| entry is positive; the first
    on a tie), "sum_positive" (its entries sum to a positive number) or ("corr_with_col", j) (the component's scores
    correlate positively with column j, i.e. its entry j is positive). scores = Z @ loadings with Z the centered
    (and, if standardize, scaled) data. Returns a dict with eigenvalues, loadings (unit eigenvectors as columns,
    p x m), scores (n x m), explained_ratio (eigenvalue / sum of all p eigenvalues), mean and scale."""
    Xv = np.asarray(X, float)
    if Xv.ndim != 2:
        raise ValueError("X must be 2-D (observations in rows, variables in columns)")
    if np.isnan(Xv).any():
        raise ValueError("X contains NaN: drop or fill rows first")
    n, p = Xv.shape
    if n - ddof <= 0:
        raise ValueError(f"need more than ddof={ddof} observations, got {n}")
    mean = Xv.mean(axis=0)
    Z = Xv - mean
    scale = np.ones(p)
    if standardize:
        scale = np.sqrt((Z**2).sum(axis=0) / (n - ddof))
        if np.any(scale == 0):
            raise ValueError("a column is constant: it has no correlation matrix (drop it or use standardize=False)")
        Z = Z / scale
    vals, vecs = np.linalg.eigh(Z.T @ Z / (n - ddof))
    order = np.argsort(vals)[::-1]
    vals, vecs = vals[order], vecs[:, order]
    total = float(vals.sum())
    m = p if n_components is None else int(n_components)
    if not 1 <= m <= p:
        raise ValueError(f"n_components must be between 1 and {p}")
    vals, vecs = vals[:m], vecs[:, :m].copy()
    for c in range(m):
        v = vecs[:, c]
        if sign_rule == "largest_positive":
            ref = v[int(np.argmax(np.abs(v)))]
        elif sign_rule == "sum_positive":
            ref = v.sum()
        elif isinstance(sign_rule, (tuple, list)) and len(sign_rule) == 2 and sign_rule[0] == "corr_with_col":
            ref = v[int(sign_rule[1])]
        else:
            raise ValueError("sign_rule must be 'largest_positive', 'sum_positive' or ('corr_with_col', j)")
        if ref < 0:
            vecs[:, c] = -v
    return {"eigenvalues": vals, "loadings": vecs, "scores": Z @ vecs, "explained_ratio": vals / total,
            "mean": mean, "scale": scale}


def cs_zscore(df, by, cols, ddof=0, zero_std=0.0, fill=None, clip=None):
    """Cross-sectional z-scores (x - group mean) / group std of each column in cols within groups of `by` (for
    example per date), with mean and std (divisor N - ddof) over the group's non-missing values. A group whose std
    is 0 or undefined gets zero_std for its non-missing values; clip=c then limits z to [-c, c]; fill, if given,
    replaces missing values last. Returns a DataFrame of z-scores with df's index and the columns cols."""
    cols = [cols] if isinstance(cols, str) else list(cols)
    keys = [by] if isinstance(by, str) else list(by)
    missing = [c for c in [*keys, *cols] if c not in df.columns]
    if missing:
        raise ValueError(f"columns not in df: {missing}")
    g = df.groupby(by, sort=False)[cols]
    mean = g.transform("mean")
    std = g.transform(lambda s: s.std(ddof=ddof))
    z = (df[cols] - mean) / std
    z = z.mask(~(std > 0) & df[cols].notna(), zero_std)
    if clip is not None:
        z = z.clip(-clip, clip)
    if fill is not None:
        z = z.fillna(fill)
    return z


def quantile_buckets(values, n_q, method="rank", tiebreak=None, by=None):
    """Quantile bucket 1..n_q of each value within groups of `by` (one group when None); missing values get <NA>.
    method="rank": order by value, ties by `tiebreak` (ascending ids; original order when None), ranks r = 0..N-1
    over the group's N non-missing values, bucket = floor(n_q * r / N) + 1. method="qcut": pandas qcut of the
    values (equal values share a bucket; duplicate edges raise ValueError). Returns a pandas Series of Int64
    buckets aligned with values."""
    import pandas as pd

    v = values if isinstance(values, pd.Series) else pd.Series(np.asarray(values, float))
    idx = v.index
    v = v.reset_index(drop=True).astype(float)
    n_q = int(n_q)
    if n_q < 1:
        raise ValueError("n_q must be a positive integer")
    if by is not None and len(by) != len(v):
        raise ValueError("by must have the same length as values")
    grp = pd.Series(np.zeros(len(v), int) if by is None else np.asarray(by), index=v.index)
    out = pd.Series(pd.NA, index=v.index, dtype="Int64")
    if method == "rank":
        if tiebreak is not None and len(tiebreak) != len(v):
            raise ValueError("tiebreak must have the same length as values")
        tb = np.arange(len(v)) if tiebreak is None else np.asarray(tiebreak)
        frame = pd.DataFrame({"v": v, "tb": tb, "g": grp}).dropna(subset=["v"])
        frame = frame.sort_values(["v", "tb"], kind="mergesort")
        r = frame.groupby("g", sort=False).cumcount()
        N = frame.groupby("g", sort=False)["v"].transform("size")
        out.loc[frame.index] = (np.floor(n_q * r / N) + 1).astype(int)
    elif method == "qcut":
        if tiebreak is not None:
            raise ValueError("tiebreak applies to method='rank' only (qcut keeps equal values together)")
        ok = v.notna()
        for _, s in v[ok].groupby(grp[ok], sort=False):
            out.loc[s.index] = pd.qcut(s, n_q, labels=False).astype(int) + 1
    else:
        raise ValueError("method must be 'rank' or 'qcut'")
    out.index = idx
    return out


def rank_ic(signal, target, by, method="spearman", min_n=3):
    """Information coefficient per group of `by` (for example per date): the correlation of signal and target over
    the group's complete pairs, on average ranks for method="spearman" or raw values for "pearson"; NaN when there
    are fewer than min_n pairs or either side is constant. Returns a dict with ic (Series indexed by group), mean,
    std (ddof=1), ir (mean / std) and n (number of non-NaN ICs)."""
    import pandas as pd

    if method not in ("spearman", "pearson"):
        raise ValueError("method must be 'spearman' or 'pearson'")
    frame = pd.DataFrame({"s": np.asarray(signal, float), "t": np.asarray(target, float), "g": np.asarray(by)})
    ics = {}
    for key, g in frame.groupby("g", sort=True):
        g = g.dropna()
        a, b = g["s"].to_numpy(), g["t"].to_numpy()
        if len(g) < max(int(min_n), 2) or np.ptp(a) == 0 or np.ptp(b) == 0:
            ics[key] = np.nan
            continue
        if method == "spearman":
            a, b = stats.rankdata(a), stats.rankdata(b)
        ics[key] = float(np.corrcoef(a, b)[0, 1])
    ic = pd.Series(ics, dtype=float)
    valid = ic.dropna()
    mean = float(valid.mean()) if len(valid) else np.nan
    std = float(valid.std(ddof=1)) if len(valid) > 1 else np.nan
    ir = mean / std if std > 0 else np.nan
    return {"ic": ic, "mean": mean, "std": std, "ir": ir, "n": len(valid)}


def grs_test(alphas, resid, factors, factor_ddof=0):
    """Gibbons-Ross-Shanken (1989) F-test that all N time-series alphas are zero, with T periods and L factors:
    GRS = (T - N - L) / N * a' S^-1 a / (1 + mu' O^-1 mu), with S = resid'resid / T, mu the factor means and O the
    factor covariance with divisor T - factor_ddof (0, the default, is the maximum-likelihood form of GRS and
    Campbell-Lo-MacKinlay), distributed F(N, T - N - L) under normal errors. Returns a dict with stat, pvalue,
    df1 and df2."""
    a = np.asarray(alphas, float).ravel()
    E = np.asarray(resid, float)
    Fm = np.asarray(factors, float)
    E = E[:, None] if E.ndim == 1 else E
    Fm = Fm[:, None] if Fm.ndim == 1 else Fm
    T, N = E.shape
    L = Fm.shape[1]
    if len(a) != N:
        raise ValueError(f"alphas has {len(a)} entries but resid has {N} columns (one per asset)")
    if len(Fm) != T:
        raise ValueError(f"factors has {len(Fm)} rows but resid has {T}")
    if np.isnan(a).any() or np.isnan(E).any() or np.isnan(Fm).any():
        raise ValueError("inputs contain NaN")
    if T - N - L <= 0:
        raise ValueError(f"need T > N + L (T={T}, N={N}, L={L})")
    mu = Fm.mean(axis=0)
    d = Fm - mu
    quad_a = float(a @ np.linalg.solve(E.T @ E / T, a))
    quad_f = float(mu @ np.linalg.solve(d.T @ d / (T - factor_ddof), mu))
    stat = (T - N - L) / N * quad_a / (1.0 + quad_f)
    return {"stat": stat, "pvalue": float(stats.f.sf(stat, N, T - N - L)), "df1": N, "df2": T - N - L}


def ipca_als(R, Z, n_factors, seed, max_iter=200, tol=1e-8, ridge=1e-10, init="unit_columns", normalize="eig"):
    """IPCA (Kelly-Pruitt-Su) r_t = Z_t Gamma f_t + e_t by alternating least squares. R is (T, N) returns, Z is
    (T, N, L) characteristics already lagged (Z[t] is known before R[t]); fill missing returns first (a common default
    is 0) since NaN raises. Default start: F0 = np.random.default_rng(seed).standard_normal((T, K)) with each column
    scaled to unit length (init="standard_normal" keeps the raw draws; an array is used as given). Each iteration does
    the Gamma step (sum_t kron(Z_t'Z_t, f_t f_t') + ridge I) then the per-period F step (G'Z_t'Z_t G + ridge I), with no
    normalisation inside the loop, and stops when abs(prev_ssr - ssr) / ssr < tol. The scale and rotation of Gamma and
    F follow the start, so match it exactly. normalize="eig" (default) rotates by the eigenvectors of F'F/T in
    descending order (F'F/T = diag(eigvals)) and flips each factor with a negative mean together with its Gamma
    column; "gamma_orthonormal" gives Gamma'Gamma = I with F'F/T diagonal (descending) and the same sign rule; "none"
    returns the raw ALS output. Returns a dict with gamma (L, K), factors (T, K), eigvals of F'F/T, iterations,
    converged, ssr, fitted, resid and total_r2 = 1 - sum e^2 / sum r^2 (uncentred)."""
    Y = np.asarray(R, dtype=float)
    X = np.asarray(Z, dtype=float)
    if Y.ndim != 2 or X.ndim != 3 or X.shape[:2] != Y.shape:
        raise ValueError(f"need R (T, N) and Z (T, N, L); got {Y.shape} and {X.shape}")
    if np.isnan(Y).any() or np.isnan(X).any():
        raise ValueError("R or Z contains NaN: fill or drop missing values first")
    T, N = Y.shape
    L, K = X.shape[2], int(n_factors)
    ZZ = np.einsum("tnl,tnm->tlm", X, X)
    ZR = np.einsum("tnl,tn->tl", X, Y)
    if isinstance(init, str):
        F = np.random.default_rng(seed).standard_normal((T, K))
        if init == "unit_columns":
            F = F / np.linalg.norm(F, axis=0)
        elif init != "standard_normal":
            raise ValueError(f"unknown init {init!r}")
    else:
        F = np.array(init, dtype=float).reshape(T, K)
    prev, conv, it, G = None, False, 0, None
    for it in range(1, int(max_iter) + 1):
        A = np.einsum("tlm,tk,tj->lkmj", ZZ, F, F).reshape(L * K, L * K)
        b = np.einsum("tl,tk->lk", ZR, F).reshape(-1)
        G = np.linalg.solve(A + ridge * np.eye(L * K), b).reshape(L, K)
        M = np.einsum("lk,tlm,mj->tkj", G, ZZ, G) + ridge * np.eye(K)
        F = np.linalg.solve(M, (ZR @ G)[..., None])[..., 0]
        ssr = float(((Y - np.einsum("tnl,lk,tk->tn", X, G, F)) ** 2).sum())
        if prev is not None and abs(prev - ssr) / ssr < tol:
            conv = True
            break
        prev = ssr
    if normalize == "gamma_orthonormal":
        Lc = np.linalg.cholesky(G.T @ G)
        G, F = G @ np.linalg.inv(Lc).T, F @ Lc
    elif normalize not in ("eig", "none"):
        raise ValueError(f"unknown normalize {normalize!r}")
    if normalize != "none":
        ev, V = np.linalg.eigh(F.T @ F / T)
        order = np.argsort(ev)[::-1]
        V = V[:, order]
        F, G = F @ V, G @ V
        sgn = np.where(F.mean(axis=0) < 0, -1.0, 1.0)
        F, G = F * sgn, G * sgn
    fitted = np.einsum("tnl,lk,tk->tn", X, G, F)
    resid = Y - fitted
    return {"gamma": G, "factors": F, "eigvals": np.sort(np.linalg.eigvalsh(F.T @ F / T))[::-1],
            "iterations": it, "converged": conv, "ssr": float((resid ** 2).sum()), "fitted": fitted, "resid": resid,
            "total_r2": 1.0 - float((resid ** 2).sum() / (Y ** 2).sum())}


def walk_forward(n_rows, window, start=None):
    """Rolling out-of-sample pairs (train, t): fit on rows t-window..t-1 (train = slice(t - window, t), never row t)
    and predict at row t, for t = start..n_rows-1 (start defaults to window, the first row with a full window); a
    forward-looking target stored on row t (for example next-period return) pairs with the prediction made at row t,
    so score prediction t against target[t] and do not shift again. Returns a list of (slice, int) tuples; use
    X[train], y[train] to fit and X[t] to predict (with pandas, df.iloc[train] and df.iloc[t]; df.loc[train, cols]
    includes row t: use df[cols].iloc[train]). Note that with a
    forward-looking target the last training row t-1 holds a target that ends at row t, which is known at t only if
    the target's horizon is one row; drop the last h-1 training rows yourself for an h-row horizon."""
    n, w = int(n_rows), int(window)
    if w < 1:
        raise ValueError("window must be at least 1")
    s = w if start is None else int(start)
    if s < w:
        raise ValueError(f"start = {s} leaves fewer than window = {w} training rows before it")
    return [(slice(t - w, t), t) for t in range(s, n)]


def pca_transform(fit, X_new):
    """Scores of new rows under a pca() fit: ((X_new - mean) / scale) @ loadings, with the fit's mean, scale and
    signs (a sign_rule flip is already in the loadings: never flip the new scores again). For a z-scored PCA whose
    PC1 must correlate positively with column j, fit with pca(X, standardize=True, ddof=0, sign_rule=("corr_with_col",
    j)). Returns an array (rows x components)."""
    X = np.atleast_2d(np.asarray(X_new, dtype=float))
    return ((X - fit["mean"]) / fit["scale"]) @ fit["loadings"]
