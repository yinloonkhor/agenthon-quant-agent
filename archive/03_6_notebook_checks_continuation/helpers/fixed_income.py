"""Day counts, rate conventions, bond analytics, par-curve bootstrapping, Nelson-Siegel-Svensson curves and key-rate
bumps. Every convention is an argument: day count, compounding ("continuous", "simple" or k payments per year as an
integer, for example 2), coupon frequency. Times are year fractions from the valuation date.
"""
from __future__ import annotations

import calendar
import datetime as _dt
import math

import numpy as np
from scipy.optimize import brentq


def _date(x):
    if isinstance(x, _dt.datetime):
        return x.date()
    if isinstance(x, _dt.date):
        return x
    if hasattr(x, "date") and callable(x.date):  # pandas Timestamp
        return x.date()
    return _dt.date.fromisoformat(str(x)[:10])


def year_fraction(start, end, convention):
    """Year fraction between two dates (date, ISO string or Timestamp) by convention "ACT/360", "ACT/365F",
    "ACT/ACT ISDA", "30/360 BOND" (ISDA bond basis: D1 31 -> 30; D2 31 -> 30 if D1 is 30 or 31) or "30E/360"
    (Eurobond: both 31 -> 30)."""
    d1, d2 = _date(start), _date(end)
    conv = convention.upper().replace(" ", "")
    if conv == "ACT/360":
        return (d2 - d1).days / 360.0
    if conv in ("ACT/ACT", "30/360", "ACT/365"):
        raise ValueError(f"{convention!r} is ambiguous: say ACT/ACT ISDA (ICMA bond accrual is coupon-period based), "
                         "30/360 BOND or 30E/360 (US end-of-February rules are not implemented), or ACT/365F")
    if conv in ("ACT/365F", "ACT/365FIXED"):
        return (d2 - d1).days / 365.0
    if conv == "ACT/ACTISDA":
        if d2 < d1:
            return -year_fraction(d2, d1, convention)
        total = 0.0
        for year in range(d1.year, d2.year + 1):
            lo = max(d1, _dt.date(year, 1, 1))
            hi = min(d2, _dt.date(year + 1, 1, 1))
            if hi > lo:
                total += (hi - lo).days / (366.0 if calendar.isleap(year) else 365.0)
        return total
    if conv in ("30/360BOND", "BONDBASIS"):
        D1, D2 = d1.day, d2.day
        if D1 == 31:
            D1 = 30
        if D2 == 31 and D1 == 30:
            D2 = 30
        return (360 * (d2.year - d1.year) + 30 * (d2.month - d1.month) + (D2 - D1)) / 360.0
    if conv in ("30E/360", "EUROBOND"):
        D1, D2 = min(d1.day, 30), min(d2.day, 30)
        return (360 * (d2.year - d1.year) + 30 * (d2.month - d1.month) + (D2 - D1)) / 360.0
    raise ValueError("convention must be ACT/360, ACT/365F, ACT/ACT ISDA, 30/360 BOND or 30E/360")


def _compounding(c):
    if c in ("continuous", "simple"):
        return c
    if isinstance(c, (int, np.integer)) and not isinstance(c, bool) and c >= 1:
        return int(c)
    raise ValueError("compounding must be 'continuous', 'simple' or a positive integer number of periods per year")


def discount_factor(rate, t, compounding):
    """Discount factor for a rate over time t: exp(-r t) ("continuous"), 1 / (1 + r t) ("simple") or
    (1 + r / k) ** (-k t) for an integer k periods per year (vectorized)."""
    c = _compounding(compounding)
    rate, t = np.asarray(rate, dtype=float), np.asarray(t, dtype=float)
    if c == "continuous":
        out = np.exp(-rate * t)
    elif c == "simple":
        out = 1.0 / (1.0 + rate * t)
    else:
        out = (1.0 + rate / c) ** (-c * t)
    return out if out.ndim else float(out)


def zero_rate(df, t, compounding):
    """The rate that gives discount factor df over time t > 0 under the compounding convention (inverse of
    discount_factor; vectorized)."""
    c = _compounding(compounding)
    df, t = np.asarray(df, dtype=float), np.asarray(t, dtype=float)
    if c == "continuous":
        out = -np.log(df) / t
    elif c == "simple":
        out = (1.0 / df - 1.0) / t
    else:
        out = c * (df ** (-1.0 / (c * t)) - 1.0)
    return out if out.ndim else float(out)


def bond_cashflows(face, coupon_rate, maturity, freq):
    """Times and amounts of a fixed-coupon bullet bond, coupons of face * coupon_rate / freq paid every 1/freq years
    counted back from maturity (times > 0 only), face repaid at maturity. Returns (times, cashflows, accrued) where
    accrued is the coupon accrued since the last (possibly unseen) coupon date, linear in time."""
    if freq < 1 or maturity <= 0:
        raise ValueError("need freq >= 1 and maturity > 0")
    n = int(math.floor(maturity * freq + 1e-9))
    times = maturity - np.arange(n, -1, -1) / freq
    times = times[times > 1e-12]
    cfs = np.full(len(times), face * coupon_rate / freq)
    cfs[-1] += face
    accrued = face * coupon_rate / freq * (1.0 - times[0] * freq) if times[0] * freq < 1 - 1e-12 else 0.0
    return times, cfs, float(accrued)


def _df_and_derivs(y, t, compounding):
    c = _compounding(compounding)
    if c == "continuous":
        d = np.exp(-y * t)
        return d, -t * d, t * t * d
    if c == "simple":
        d = 1.0 / (1.0 + y * t)
        return d, -t * d**2, 2 * t * t * d**3
    base = 1.0 + y / c
    d = base ** (-c * t)
    return d, -t * base ** (-c * t - 1), t * (t + 1.0 / c) * base ** (-c * t - 2)


def price_from_yield(times, cashflows, y, compounding):
    """Present value of cash flows discounted at one yield y with the stated compounding (dirty price when the
    cash flows are all future flows)."""
    d, _, _ = _df_and_derivs(y, np.asarray(times, float), compounding)
    return float(np.sum(np.asarray(cashflows, float) * d))


def yield_from_price(times, cashflows, price, compounding, lo=-0.5, hi=2.0):
    """Yield y with price_from_yield(times, cashflows, y, compounding) = price (bracketing root search)."""
    f = lambda y: price_from_yield(times, cashflows, y, compounding) - price  # noqa: E731
    return brentq(f, lo, hi, xtol=1e-14, rtol=1e-14, maxiter=500)


def bond_risk(times, cashflows, y, compounding):
    """Yield sensitivities at yield y: dict with price, macaulay (sum t PV / P), modified (-dP/dy / P under the stated
    compounding, which is macaulay / (1 + y/k) for k periods a year), dv01 (-dP/dy * 0.0001) and convexity
    (d2P/dy2 / P)."""
    t, cf = np.asarray(times, float), np.asarray(cashflows, float)
    d, d1, d2 = _df_and_derivs(y, t, compounding)
    price = float(np.sum(cf * d))
    dp = float(np.sum(cf * d1))
    return {"price": price, "macaulay": float(np.sum(t * cf * d) / price), "modified": -dp / price,
            "dv01": -dp * 1e-4, "convexity": float(np.sum(cf * d2) / price)}


def bootstrap_par_curve(maturities, par_rates, freq):
    """Discount factors from par yields given on the full coupon grid 1/freq, 2/freq, ... (no gaps), each bond paying
    par_rate / freq per period and pricing at par: D_n = (1 - c/freq * sum_{i<n} D_i) / (1 + c/freq). Returns
    (times, dfs). With gaps in the grid, fill them the way the task says (interpolating par rates, or zero rates
    inside a root-finding bootstrap); this function does not choose."""
    m = np.asarray(maturities, float)
    c = np.asarray(par_rates, float)
    grid = np.arange(1, len(m) + 1) / freq
    if len(m) != len(c) or not np.allclose(m, grid, atol=1e-9):
        raise ValueError(f"maturities must be the full coupon grid {grid.tolist()}; with gaps, bootstrap with the "
                         "task's interpolation rule (par rates, or zero rates solved instrument by instrument)")
    dfs = np.empty(len(m))
    for n in range(len(m)):
        coupon = c[n] / freq
        dfs[n] = (1.0 - coupon * dfs[:n].sum()) / (1.0 + coupon)
    return grid, dfs


def nelson_siegel(t, beta0, beta1, beta2, tau):
    """Nelson-Siegel zero yield beta0 + beta1 L1 + beta2 L2 with L1 = (1 - e^{-t/tau}) / (t/tau) and L2 = L1 - e^{-t/tau};
    at t = 0 the limit beta0 + beta1 (vectorized)."""
    t = np.asarray(t, float)
    x = t / tau
    with np.errstate(divide="ignore", invalid="ignore"):
        l1 = np.where(x > 1e-12, (1 - np.exp(-x)) / x, 1.0 - x / 2)
    out = beta0 + beta1 * l1 + beta2 * (l1 - np.exp(-x))
    return out if out.ndim else float(out)


def svensson(t, beta0, beta1, beta2, beta3, tau1, tau2):
    """Svensson zero yield: nelson_siegel(t, beta0, beta1, beta2, tau1) plus beta3 (L1(t/tau2) - e^{-t/tau2})."""
    t = np.asarray(t, float)
    x2 = t / tau2
    with np.errstate(divide="ignore", invalid="ignore"):
        l1b = np.where(x2 > 1e-12, (1 - np.exp(-x2)) / x2, 1.0 - x2 / 2)
    out = np.asarray(nelson_siegel(t, beta0, beta1, beta2, tau1)) + beta3 * (l1b - np.exp(-x2))
    return out if out.ndim else float(out)


def key_rate_bump(times, key_tenors, index, size):
    """Key-rate (triangular) shift at key_tenors[index]: `size` at that tenor, falling linearly to 0 at the
    neighbouring key tenors, flat beyond the first and last key tenors. The bumps over all indices add up to a parallel
    shift. Returns the shift at each time (add it to zero rates or yields as the task says)."""
    t = np.asarray(times, float)
    k = np.asarray(key_tenors, float)
    if np.any(np.diff(k) <= 0):
        raise ValueError("key_tenors must increase")
    if not -len(k) <= index < len(k):
        raise IndexError("index outside key_tenors")
    index %= len(k)  # -1 means the last key tenor
    w = np.zeros_like(t)
    here = k[index]
    if index > 0:
        left = k[index - 1]
        sel = (t > left) & (t <= here)
        w[sel] = (t[sel] - left) / (here - left)
    else:
        w[t <= here] = 1.0
    if index < len(k) - 1:
        right = k[index + 1]
        sel = (t > here) & (t < right)
        w[sel] = (right - t[sel]) / (right - here)
    else:
        w[t >= here] = 1.0
    return size * w
