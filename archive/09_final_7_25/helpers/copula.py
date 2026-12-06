"""Copulas: pseudo-observations, Kendall's tau to parameter, log-densities, samplers and tail dependence for the
Gaussian, Student-t (correlation matrix R or a bivariate rho) and the bivariate Archimedean Clayton, Gumbel and Frank
families. Samplers draw from the numpy Generator you pass, in the order each docstring states; when a task prescribes
its own sampling steps, follow the task. family "t" also accepts "student_t" / "student-t"; these are argument names
only: name the families in your outputs exactly as the task does.
"""
from __future__ import annotations

import math
import warnings

import numpy as np
from scipy import integrate, optimize, stats

FAMILIES = ("gaussian", "t", "clayton", "gumbel", "frank")
_ALIASES = {"student_t": "t", "student-t": "t", "studentt": "t", "student": "t", "normal": "gaussian"}


def _family(name):
    """5_12: a task's own family name ("student_t") maps to the internal one."""
    key = str(name).strip().lower()
    return _ALIASES.get(key, key)


def _corr(param, d=2):
    R = np.asarray(param, float)
    if R.ndim == 0:
        R = np.array([[1.0, float(R)], [float(R), 1.0]])
    if R.shape != (R.shape[0], R.shape[0]) or not np.allclose(np.diag(R), 1.0):
        raise ValueError("param must be a correlation (rho or a matrix with unit diagonal)")
    return R


def pseudo_observations(data, denominator):
    """Column-wise ranks (ties averaged) divided by n + 1 (denominator="n_plus_1", the usual choice keeping values
    inside (0, 1)) or by n ("n")."""
    a = np.asarray(data, float)
    ranks = np.apply_along_axis(stats.rankdata, 0, a)
    if denominator == "n_plus_1":
        return ranks / (len(a) + 1)
    if denominator == "n":
        return ranks / len(a)
    raise ValueError("denominator must be 'n_plus_1' or 'n'")


def _frank_tau(theta):
    if abs(theta) < 1e-8:
        return 0.0
    debye = integrate.quad(lambda t: t / math.expm1(t) if t != 0 else 1.0, 0.0, theta, epsabs=1e-14, epsrel=1e-13)[0] / theta
    return 1.0 - 4.0 / theta * (1.0 - debye)


def kendall_tau_to_param(tau, family):
    """Copula parameter with the given Kendall's tau: gaussian and t rho = sin(pi tau / 2), clayton 2 tau / (1 - tau),
    gumbel 1 / (1 - tau), frank solved from 1 - 4 / theta (1 - D1(theta)) (D1 the Debye function); for tau <= 0
    clayton and gumbel return independence (0 and 1) with a warning, since they cannot fit negative dependence.

    When a task states its own rule for non-positive tau (skip the pair, clip theta to a minimum), follow it."""
    family = _family(family)
    if family in ("gaussian", "t"):
        return math.sin(math.pi * tau / 2)
    if family == "clayton":
        if tau <= 0:
            warnings.warn(f"Clayton cannot fit tau = {tau} <= 0: returning theta = 0 (independence)")
            return 0.0
        return 2 * tau / (1 - tau)
    if family == "gumbel":
        if tau < 0:
            warnings.warn(f"Gumbel cannot fit tau = {tau} < 0: returning theta = 1 (independence)")
            return 1.0
        return 1 / (1 - tau)
    if family == "frank":
        if tau == 0:
            return 0.0
        lo, hi = (1e-6, 200.0) if tau > 0 else (-200.0, -1e-6)
        return optimize.brentq(lambda th: _frank_tau(th) - tau, lo, hi, xtol=1e-12, rtol=1e-12)
    raise ValueError(f"family must be one of {FAMILIES}")


def param_to_kendall_tau(param, family):
    """Kendall's tau implied by a copula parameter (inverse of kendall_tau_to_param)."""
    family = _family(family)
    if family in ("gaussian", "t"):
        return 2 / math.pi * math.asin(param)
    if family == "clayton":
        return param / (param + 2)
    if family == "gumbel":
        return 1 - 1 / param
    if family == "frank":
        return _frank_tau(param)
    raise ValueError(f"family must be one of {FAMILIES}")


def copula_logpdf(u, family, param, df=None):
    """Log copula density at the rows of u (n x d, values in (0, 1)) for family "gaussian" or "t" (param rho or a
    correlation matrix; t also df), or the bivariate "clayton" (theta >= 0), "gumbel" (theta >= 1), "frank" (theta != 0);
    clayton theta = 0 is independence (log-density 0)."""
    family = _family(family)
    u = np.atleast_2d(np.asarray(u, float))
    if np.any(u <= 0) or np.any(u >= 1):
        raise ValueError("u must lie strictly inside (0, 1)")
    if family == "gaussian":
        R = _corr(param)
        z = stats.norm.ppf(u)
        inv = np.linalg.inv(R)
        _, logdet = np.linalg.slogdet(R)
        return -0.5 * logdet - 0.5 * np.einsum("ij,jk,ik->i", z, inv - np.eye(len(R)), z)
    if family == "t":
        if df is None:
            raise ValueError("the t copula needs df")
        R = _corr(param)
        x = stats.t.ppf(u, df)
        joint = stats.multivariate_t(loc=np.zeros(len(R)), shape=R, df=df).logpdf(x)
        return joint - stats.t.logpdf(x, df).sum(axis=1)
    if u.shape[1] != 2:
        raise ValueError(f"{family} is implemented for two dimensions")
    a, b = u[:, 0], u[:, 1]
    th = float(param)
    if family == "clayton":
        if th < 0:
            raise ValueError("Clayton needs theta >= 0")
        if th == 0:
            return np.zeros(len(u))  # independence
        return (np.log1p(th) - (1 + th) * (np.log(a) + np.log(b))
                - (2 + 1 / th) * np.log(a ** (-th) + b ** (-th) - 1))
    if family == "gumbel":
        if th < 1:
            raise ValueError("Gumbel needs theta >= 1")
        la, lb = -np.log(a), -np.log(b)
        A = la**th + lb**th
        Ath = A ** (1 / th)
        return (-Ath - np.log(a) - np.log(b) + (th - 1) * (np.log(la) + np.log(lb))
                + (1 / th - 2) * np.log(A) + np.log(Ath + th - 1))
    if family == "frank":
        if th == 0:
            raise ValueError("Frank needs theta != 0 (theta = 0 is independence)")
        em = -np.expm1(-th)  # 1 - e^{-theta}
        num = th * em * np.exp(-th * (a + b))
        den = (em - (-np.expm1(-th * a)) * (-np.expm1(-th * b))) ** 2
        return np.log(num / den)
    raise ValueError(f"family must be one of {FAMILIES}")


def copula_sample(n, family, param, rng, df=None):
    """n draws (n x d) of a "gaussian", "t", "clayton", "gumbel" or "frank" copula from numpy Generator rng, in a fixed
    draw order (when a task prescribes its own sampling steps, follow the task). Draw order: gaussian z = rng.standard_normal((n, d)) @ chol(R).T;
    t the same z, then w = rng.chisquare(df, n), x = z / sqrt(w / df); clayton v = rng.gamma(1/theta, 1, n) then
    e = rng.exponential(size=(n, 2)); gumbel (Marshall-Olkin with a Kanter stable variable) angle =
    rng.uniform(0, pi, n), w = rng.exponential(size=n), e = rng.exponential(size=(n, 2)); frank (conditional
    inversion) uw = rng.uniform(size=(n, 2))."""
    family = _family(family)
    if family in ("gaussian", "t"):
        R = _corr(param)
        z = rng.standard_normal((n, len(R))) @ np.linalg.cholesky(R).T
        if family == "gaussian":
            return stats.norm.cdf(z)
        if df is None:
            raise ValueError("the t copula needs df")
        w = rng.chisquare(df, n)
        return stats.t.cdf(z / np.sqrt(w / df)[:, None], df)
    th = float(param)
    if family == "clayton":
        if th < 0:
            raise ValueError("Clayton needs theta >= 0")
        if th == 0:
            return rng.uniform(size=(n, 2))  # independence
        v = rng.gamma(1 / th, 1.0, n)
        e = rng.exponential(size=(n, 2))
        return (1 + e / v[:, None]) ** (-1 / th)
    if family == "gumbel":
        if th < 1:
            raise ValueError("Gumbel needs theta >= 1")
        al = 1 / th
        angle = rng.uniform(0, np.pi, n)
        w = rng.exponential(size=n)
        with np.errstate(divide="ignore", invalid="ignore"):
            v = (np.sin(al * angle) / np.sin(angle) ** (1 / al)) * (np.sin((1 - al) * angle) / w) ** ((1 - al) / al)
        if al == 1:
            v = np.ones(n)
        e = rng.exponential(size=(n, 2))
        return np.exp(-((e / v[:, None]) ** al))
    if family == "frank":
        uw = rng.uniform(size=(n, 2))
        if th == 0:
            return uw  # theta = 0 is independence
        a, w = uw[:, 0], uw[:, 1]
        g = np.expm1(-th)  # e^{-theta} - 1
        v = -np.log1p(w * g / (w + (1 - w) * np.exp(-th * a))) / th
        return np.column_stack([a, v])
    raise ValueError(f"family must be one of {FAMILIES}")


def tail_dependence(family, param, df=None):
    """(lower, upper) tail-dependence coefficients: gaussian (0, 0) for rho < 1; t both 2 t_{df+1}(-sqrt((df + 1)
    (1 - rho) / (1 + rho))); clayton (2^(-1/theta), 0); gumbel (0, 2 - 2^(1/theta)); frank (0, 0)."""
    family = _family(family)
    if family == "gaussian":
        return (0.0, 0.0) if param < 1 else (1.0, 1.0)
    if family == "t":
        if df is None:
            raise ValueError("the t copula needs df")
        lam = 2 * stats.t.cdf(-math.sqrt((df + 1) * (1 - param) / (1 + param)), df + 1)
        return float(lam), float(lam)
    if family == "clayton":
        return (2 ** (-1 / param) if param > 0 else 0.0), 0.0
    if family == "gumbel":
        return 0.0, 2 - 2 ** (1 / param)
    if family == "frank":
        return 0.0, 0.0
    raise ValueError(f"family must be one of {FAMILIES}")
