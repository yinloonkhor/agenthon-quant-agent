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


def _datetime(x):
    if isinstance(x, _dt.datetime):
        return x
    if isinstance(x, _dt.date):
        return _dt.datetime(x.year, x.month, x.day)
    if isinstance(x, np.datetime64):
        return x.astype("datetime64[us]").item()
    if hasattr(x, "to_pydatetime"):  # pandas Timestamp
        return x.to_pydatetime()
    return _dt.datetime.fromisoformat(str(x).strip())


def year_fraction(start, end, convention, intraday=False):
    """Year fraction between two dates or timestamps by convention; with timestamps that carry a time of day, pass
    intraday=True for ACT conventions (exact elapsed time; .days would drop the hours). Conventions: "ACT/360", "ACT/365F" (also
    written "ACT/365": days / 365, as tasks use it), "ACT/365.25" (days / 365.25), "ACT/ACT ISDA", "30/360 BOND" (ISDA
    bond basis: D1 31 -> 30; D2 31 -> 30 if D1 is 30 or 31), "30/360 US" (SIA: bond basis plus the end-of-February
    rules) or "30E/360" (Eurobond: both 31 -> 30). With intraday=True the ACT/360, ACT/365F and ACT/365.25 counts use
    the exact elapsed time including any time of day (seconds / 86400 / basis; both inputs naive or both
    timezone-aware); the other conventions always count whole dates."""
    conv = convention.upper().replace(" ", "").replace("_", "")  # 4_12: "30/360_US" was sent in train runs
    act_basis = {"ACT/360": 360.0, "ACT/365": 365.0, "ACT/365F": 365.0, "ACT/365FIXED": 365.0, "ACT/365.25": 365.25}
    if conv in act_basis:
        # 4_12: intraday times (for example option expiries at 16:00) as an explicit switch; default whole days
        if intraday:
            try:
                elapsed = _datetime(end) - _datetime(start)
            except TypeError as exc:
                raise ValueError("intraday=True needs both times naive or both timezone-aware") from exc
            return elapsed.total_seconds() / 86400.0 / act_basis[conv]
        return (_date(end) - _date(start)).days / act_basis[conv]
    d1, d2 = _date(start), _date(end)
    if conv == "ACT/ACT":
        raise ValueError(f"{convention!r} is ambiguous: say ACT/ACT ISDA (ICMA bond accrual is coupon-period based)")
    if conv == "30/360":
        # 4_12: name the three variants so the model picks one in a single step
        raise ValueError(f"{convention!r} is ambiguous: say \"30/360 BOND\" (ISDA bond basis: D1 31 -> 30, D2 31 -> 30 "
                         "if D1 is 30 or 31), \"30/360 US\" (SIA: bond basis plus end-of-February rules) or \"30E/360\" "
                         "(Eurobond: both 31 -> 30)")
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
    # 4_10: 30/360 US (SIA), with its end-of-February rules; yield curve asked for it in 5 calls over 2 runs of 4_9
    if conv in ("30/360US", "30U/360", "30/360SIA"):
        def feb_end(d):
            return d.month == 2 and d.day == calendar.monthrange(d.year, 2)[1]
        D1, D2 = d1.day, d2.day
        if feb_end(d1) and feb_end(d2):
            D2 = 30
        if feb_end(d1):
            D1 = 30
        if D2 == 31 and D1 >= 30:
            D2 = 30
        if D1 == 31:
            D1 = 30
        return (360 * (d2.year - d1.year) + 30 * (d2.month - d1.month) + (D2 - D1)) / 360.0
    raise ValueError("convention must be ACT/360, ACT/365F, ACT/365.25, ACT/ACT ISDA, 30/360 BOND, 30/360 US or 30E/360")


PERIOD_NAMES = {"annual": 1, "annually": 1, "semiannual": 2, "semi-annual": 2, "semiannually": 2, "quarterly": 4,
                "monthly": 12}  # 4_12: compounding="semiannual" was sent in train runs


def _compounding(c):
    if c in ("continuous", "simple"):
        return c
    if isinstance(c, str) and c.strip().lower().replace("_", "-") in PERIOD_NAMES:
        return PERIOD_NAMES[c.strip().lower().replace("_", "-")]
    if isinstance(c, (int, np.integer)) and not isinstance(c, bool) and c >= 1:
        return int(c)
    raise ValueError("compounding must be 'continuous', 'simple', a positive integer number of periods per year, or "
                     "'annual', 'semiannual', 'quarterly', 'monthly'")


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
        raise ValueError(f"maturities must be the full coupon grid {grid.tolist()}; with gaps, use "
                         "bootstrap_par_curve_gaps (zero rates interpolated between maturities), or interpolate the "
                         "par rates onto the full grid if the task says so")
    dfs = np.empty(len(m))
    for n in range(len(m)):
        coupon = c[n] / freq
        dfs[n] = (1.0 - coupon * dfs[:n].sum()) / (1.0 + coupon)
    return grid, dfs


def bootstrap_par_curve_gaps(maturities, par_rates, freq, compounding="continuous", interp="linear_zero"):
    """Zero rates from par yields at maturities with gaps (for example 1, 2, 3, 5, 7, 10 with annual coupons), solved
    maturity by maturity: each bond pays par_rate / freq per period at i/freq up to its maturity and prices at par;
    a maturity shorter than one coupon period (a bill, for example 0.25 with freq 2) is one payment at maturity,
    1 = (1 + par_rate * T) * DF(T); coupon dates between two known maturities take an interpolated value
    ("linear_zero": zero rates linear in time; "log_linear_df": log discount factors linear in time), and dates
    before the first maturity take its zero rate (flat). Zero rates use the given compounding. Returns (maturities,
    zero_rates, dfs). If the task fills gaps by interpolating par rates instead, interpolate them onto the full grid
    and use bootstrap_par_curve."""
    m = np.asarray(maturities, float)
    c = np.asarray(par_rates, float)
    if len(m) != len(c) or len(m) == 0 or np.any(np.diff(m) <= 0) or m[0] <= 0:
        raise ValueError("maturities must be positive and increasing, one par rate each")
    if interp not in ("linear_zero", "log_linear_df"):
        raise ValueError('interp must be "linear_zero" or "log_linear_df"')
    known_t: list[float] = []
    known_z: list[float] = []

    def zero_at(t, z_new, t_new):
        ts, zs = known_t + [t_new], known_z + [z_new]
        if t <= ts[0]:
            return zs[0]
        if interp == "linear_zero":
            return float(np.interp(t, ts, zs))
        logs = [math.log(float(discount_factor(z, s, compounding))) for z, s in zip(zs, ts)]
        df = math.exp(float(np.interp(t, ts, logs)))
        return float(zero_rate(df, t, compounding))

    dfs = []
    for T, rate in zip(m, c):
        if T < 1 / freq - 1e-9:  # 4_9: a bill shorter than one coupon period, one payment at maturity
            df = 1.0 / (1.0 + rate * T)
            known_t.append(float(T))
            known_z.append(float(zero_rate(df, T, compounding)))
            dfs.append(df)
            continue
        n = int(round(T * freq))
        if abs(n / freq - T) > 1e-9:
            raise ValueError(f"maturity {T} is not on the coupon grid of frequency {freq} (only maturities shorter "
                             "than one coupon period may be off the grid)")
        dates = np.arange(1, n + 1) / freq
        coupon = rate / freq

        def gap(z):
            pv = sum(coupon * float(discount_factor(zero_at(t, z, T), t, compounding)) for t in dates)
            return pv + float(discount_factor(z, T, compounding)) - 1.0

        z = brentq(gap, -0.5, 2.0, xtol=1e-14, maxiter=200)
        known_t.append(float(T))
        known_z.append(z)
        dfs.append(float(discount_factor(z, T, compounding)))
    return m, np.array(known_z), np.array(dfs)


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


def key_rate_bump(times, key_tenors, index, size, shape="triangular"):
    """Key-rate shift at key_tenors[index]: shape="triangular" is `size` at that tenor, falling linearly to 0 at the
    neighbouring key tenors, flat beyond the first and last key tenors (the bumps over all indices add up to a parallel
    shift); shape="point" is `size` only at times equal to that tenor (within 1e-12) and 0 elsewhere. Returns the shift
    at each time (add it to zero rates or yields as the task says)."""
    if shape not in ("triangular", "point"):
        raise ValueError('shape must be "triangular" (linear to the neighbouring key tenors) or "point" (the key tenor '
                         'node only)')
    t = np.asarray(times, float)
    k = np.asarray(key_tenors, float)
    if np.any(np.diff(k) <= 0):
        raise ValueError("key_tenors must increase")
    if not -len(k) <= index < len(k):
        raise IndexError("index outside key_tenors")
    index %= len(k)  # -1 means the last key tenor
    w = np.zeros_like(t)
    here = k[index]
    if shape == "point":  # 4_12: a bump of one curve node, nothing interpolated around it
        w[np.abs(t - here) <= 1e-12] = 1.0
        return size * w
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


def interp_curve(t_nodes, values, t, kind, method, compounding):
    """Zero rates and discount factors at times t from a curve given at node times as zero rates (kind="zero") or
    discount factors (kind="df"), interpolating by method "linear_zero" (zero rates linear in time), "log_linear_df"
    (log discount factors linear in time) or "linear_df" (discount factors linear in time). Outside the nodes the zero
    rate is flat (the first or last node's). Zero rates use the compounding of discount_factor ("continuous", "simple"
    or k periods per year). Returns (zero_rates, dfs) at t (floats for a scalar t, arrays otherwise)."""
    if kind not in ("zero", "df"):
        raise ValueError('kind must be "zero" (values are zero rates) or "df" (values are discount factors)')
    if method not in ("linear_zero", "log_linear_df", "linear_df"):
        raise ValueError('method must be "linear_zero", "log_linear_df" or "linear_df"')
    c = _compounding(compounding)
    tn, v = np.asarray(t_nodes, float).ravel(), np.asarray(values, float).ravel()
    if len(tn) == 0 or len(tn) != len(v):
        raise ValueError("need one value per node time and at least one node")
    if tn[0] <= 0 or np.any(np.diff(tn) <= 0):
        raise ValueError("node times must be positive and increasing (drop a t = 0 node with DF 1: left of the first "
                         "node the zero rate is flat anyway)")
    if kind == "df":
        if np.any(v <= 0):
            raise ValueError("discount factors must be positive")
        zn, dfn = np.asarray(zero_rate(v, tn, c), float), v
    else:
        zn, dfn = v, np.asarray(discount_factor(v, tn, c), float)
    tq = np.asarray(t, float)
    x = np.atleast_1d(tq)
    if np.any(x < 0):
        raise ValueError("times t must be >= 0")
    z = np.empty_like(x)
    df = np.empty_like(x)
    left, right = x < tn[0], x > tn[-1]
    inside = ~(left | right)
    z[left], z[right] = zn[0], zn[-1]
    xi = x[inside]
    if method == "linear_zero":
        z[inside] = np.interp(xi, tn, zn)
    else:
        if method == "log_linear_df":
            d = np.exp(np.interp(xi, tn, np.log(dfn)))
        else:
            d = np.interp(xi, tn, dfn)
        z[inside] = zero_rate(d, xi, c)
        df[inside] = d
    outside = ~inside if method != "linear_zero" else np.ones_like(x, dtype=bool)
    df[outside] = discount_factor(z[outside], x[outside], c)
    if tq.ndim == 0:
        return float(z[0]), float(df[0])
    return z.reshape(tq.shape), df.reshape(tq.shape)


def _weekend(weekend):
    days = tuple(int(w) for w in weekend)
    if any(not 0 <= w <= 6 for w in days) or len(set(days)) >= 7:
        raise ValueError("weekend must be weekday numbers 0 (Monday) to 6 (Sunday), not all seven")
    return days


def _is_business(d, holidays, weekend):
    return d.weekday() not in weekend and d not in holidays


def add_business_days(d, n, holidays=(), weekend=(5, 6)):
    """Date n business days after d (before it for n < 0), skipping weekend weekdays (0 = Monday) and holiday dates,
    with d itself not counted (like Excel WORKDAY). A Saturday plus 1 is the Monday and minus 1 the Friday; n = 0
    returns d unchanged. Returns a datetime.date."""
    if int(n) != n:
        raise ValueError("n must be a whole number of business days")
    n = int(n)
    hol, wk = {_date(h) for h in holidays}, _weekend(weekend)
    out, step = _date(d), (1 if n > 0 else -1)
    for _ in range(abs(n)):
        out += _dt.timedelta(days=step)
        while not _is_business(out, hol, wk):
            out += _dt.timedelta(days=step)
    return out


def _roll(d, roll, hol, wk):
    if roll == "none":
        return d
    fwd = d
    while not _is_business(fwd, hol, wk):
        fwd += _dt.timedelta(days=1)
    back = d
    while not _is_business(back, hol, wk):
        back -= _dt.timedelta(days=1)
    if roll == "following":
        return fwd
    if roll == "preceding":
        return back
    if roll == "modified_following":
        return fwd if fwd.month == d.month else back
    return back if back.month == d.month else fwd  # modified_preceding


def add_months(d, m, roll, holidays=(), weekend=(5, 6), eom=False):
    """Date m calendar months after d (before it for m < 0), then adjusted by roll "none", "following", "preceding",
    "modified_following" (following unless that leaves the month, then preceding) or "modified_preceding". A day
    missing from the target month becomes its last day (Jan 31 + 1 month = Feb 28 or 29); with eom=True a d on the
    last day of its month maps to the last day of the target month (Feb 28 + 1 month = Mar 31). Business days skip
    weekend weekdays (0 = Monday) and the holiday dates. Returns a datetime.date."""
    rolls = ("none", "following", "preceding", "modified_following", "modified_preceding")
    if roll not in rolls:
        raise ValueError(f"roll must be one of {rolls}")
    if int(m) != m:
        raise ValueError("m must be a whole number of months")
    d0 = _date(d)
    total = d0.year * 12 + (d0.month - 1) + int(m)
    year, month = divmod(total, 12)
    month += 1
    last = calendar.monthrange(year, month)[1]
    at_end = d0.day == calendar.monthrange(d0.year, d0.month)[1]
    day = last if (eom and at_end) else min(d0.day, last)
    return _roll(_dt.date(year, month, day), roll, {_date(h) for h in holidays}, _weekend(weekend))


class LogLinearCurve:
    """Discount curve from (times, discount factors): log-linear interpolation of P(0,t) (piecewise-flat forwards),
    P(0,0) = 1, flat-forward extrapolation past the last node. bump adds a parallel continuous zero-rate shift
    (1e-4 = +1bp). Methods: P(T), logP(T), f(T) (instantaneous forward, right-continuous), zero(T)."""

    def __init__(self, times, dfs, bump=0.0):
        order = np.argsort(np.asarray(times, dtype=float))
        t = np.asarray(times, dtype=float)[order]
        self.t = np.concatenate([[0.0], t])
        self.lp = np.concatenate([[0.0], np.log(np.asarray(dfs, dtype=float)[order])]) - bump * self.t
        self.fwd = -np.diff(self.lp) / np.diff(self.t)

    def logP(self, T):
        T = float(T)
        if T <= self.t[-1]:
            return float(np.interp(T, self.t, self.lp))
        return float(self.lp[-1] - self.fwd[-1] * (T - self.t[-1]))

    def P(self, T):
        return math.exp(self.logP(T))

    def f(self, T):
        i = int(np.searchsorted(self.t, float(T), side="right")) - 1
        return float(self.fwd[min(max(i, 0), len(self.fwd) - 1)])

    def zero(self, T):
        return -self.logP(T) / T if T > 0 else self.f(0.0)


def log_linear_curve(times, dfs, bump=0.0):
    """Discount curve for the hw_* functions, log-linear in P(0,t) (piecewise-flat forwards, flat-forward
    extrapolation); bump = parallel continuous zero shift (1e-4 = +1bp). Returns an object with .P(T), .logP(T),
    .f(T) (instantaneous forward) and .zero(T)."""
    return LogLinearCurve(times, dfs, bump)

def hw_B(a, t, T):
    """Hull-White / Vasicek B(t,T) = (1 - exp(-a (T - t))) / a."""
    return (1.0 - math.exp(-a * (T - t))) / a


def hw_bond(curve, a, sigma, t, T, r):
    """Hull-White zero-coupon bond P(t,T) given the short rate r at t, on curve (from log_linear_curve). It is
    P(0,T)/P(0,t) exp(B f(0,t) - sigma^2/(4a) (1 - exp(-2at)) B^2 - B r). At t = 0 with
    r = curve.f(0) it returns the curve's P(0,T) exactly (the usual verification)."""
    if T <= t:
        return 1.0
    b = hw_B(a, t, T)
    ln_a = curve.logP(T) - curve.logP(t) + b * curve.f(t) - sigma**2 / (4 * a) * (1 - math.exp(-2 * a * t)) * b * b
    return math.exp(ln_a - b * r)


def hw_bond_option(curve, a, sigma, T, S, X, option="put"):
    """Hull-White price at 0 of an option expiring at T on the zero-coupon bond maturing at S, strike X. Formula:
    sp = sigma sqrt((1 - exp(-2aT))/(2a)) B(T,S), h = ln(P(0,S)/(X P(0,T)))/sp + sp/2; call = P(0,S)N(h) -
    X P(0,T)N(h - sp), put = X P(0,T)N(sp - h) - P(0,S)N(-h)."""
    from scipy.stats import norm

    sp = sigma * math.sqrt((1 - math.exp(-2 * a * T)) / (2 * a)) * hw_B(a, T, S)
    pt, ps = curve.P(T), curve.P(S)
    h = math.log(ps / (X * pt)) / sp + sp / 2
    if option == "call":
        return ps * norm.cdf(h) - X * pt * norm.cdf(h - sp)
    if option == "put":
        return X * pt * norm.cdf(sp - h) - ps * norm.cdf(-h)
    raise ValueError("option must be 'call' or 'put'")


def hw_caplet(curve, a, sigma, T1, T2, K, notional=1.0, kind="caplet"):
    """Hull-White caplet (or kind="floorlet") resetting at T1, paying at T2, strike K. Simple rate, accrual T2 - T1;
    caplet = (1 + K tau) put on P(T1,T2) with strike 1/(1 + K tau); floorlet = the call."""
    tau = T2 - T1
    option = {"caplet": "put", "floorlet": "call"}[kind]
    return notional * (1 + K * tau) * hw_bond_option(curve, a, sigma, T1, T2, 1 / (1 + K * tau), option)


def hw_swaption_jamshidian(curve, a, sigma, T0, pay_times, coupons, payer=True):
    """Hull-White European swaption by Jamshidian, expiry T0, on the bond paying coupons[i] at pay_times[i]. Coupons
    are K tau_i, plus 1 at the last date; r* solves sum c_i P(T0,t_i,r*) = 1; payer = sum c_i put_i(X_i = P(T0,t_i,r*)),
    receiver = the calls. Returns (price per unit notional, r_star)."""
    def gap(r):
        return sum(c * hw_bond(curve, a, sigma, T0, t, r) for t, c in zip(pay_times, coupons)) - 1.0

    r_star = brentq(gap, -1.0, 1.0, xtol=1e-14)
    option = "put" if payer else "call"
    price = sum(c * hw_bond_option(curve, a, sigma, T0, t, hw_bond(curve, a, sigma, T0, t, r_star), option)
                for t, c in zip(pay_times, coupons))
    return price, r_star


def hw_tree(curve, a, sigma, dt, n_steps):
    """Hull-White trinomial tree fitted to curve (sum(Q[m]) = P(0, m dt)). Hull's construction: h = sigma sqrt(3 dt),
    j_max = ceil(0.184/(a dt)), M = exp(-a dt) - 1, edge branching at +-j_max, alpha[m] by forward induction with
    Arrow-Debreu prices Q. Node rate at step m is alpha[m] + j h (the
    dt-period continuously compounded rate). Returns a dict with Q, alpha, rates(m) and the tree's arrays, also
    usable as tree.Q and tree.P(T) (the tree's zero-coupon price, = P(0, T) of the curve)."""
    h = sigma * math.sqrt(3 * dt)
    jmax = max(1, int(math.ceil(0.184 / (a * dt))))
    big_m = math.exp(-a * dt) - 1
    js = np.arange(-jmax, jmax + 1)
    nj = len(js)
    pu, pm, pd, k = np.empty(nj), np.empty(nj), np.empty(nj), np.empty(nj, int)
    for i, j in enumerate(js):
        jm = j * big_m
        if j == jmax:
            k[i] = j - 1
            pu[i], pm[i], pd[i] = 7 / 6 + (jm * jm + 3 * jm) / 2, -1 / 3 - jm * jm - 2 * jm, 1 / 6 + (jm * jm + jm) / 2
        elif j == -jmax:
            k[i] = j + 1
            pu[i], pm[i], pd[i] = 1 / 6 + (jm * jm - jm) / 2, -1 / 3 - jm * jm + 2 * jm, 7 / 6 + (jm * jm - 3 * jm) / 2
        else:
            k[i] = j
            pu[i], pm[i], pd[i] = 1 / 6 + (jm * jm + jm) / 2, 2 / 3 - jm * jm, 1 / 6 + (jm * jm - jm) / 2
    alpha = np.zeros(n_steps + 1)
    qs = []
    q = np.zeros(nj)
    q[jmax] = 1.0
    for m in range(n_steps + 1):
        qs.append(q.copy())
        alpha[m] = (math.log(np.sum(q * np.exp(-js * h * dt))) - curve.logP((m + 1) * dt)) / dt
        if m == n_steps:
            break
        disc = q * np.exp(-(alpha[m] + js * h) * dt)
        nxt = np.zeros(nj)
        for i in range(nj):
            c = k[i] + jmax
            nxt[c + 1] += disc[i] * pu[i]
            nxt[c] += disc[i] * pm[i]
            nxt[c - 1] += disc[i] * pd[i]
        q = nxt
    tree = HWTree(dt=dt, h=h, jmax=jmax, js=js, pu=pu, pm=pm, pd=pd, k=k, alpha=alpha, Q=qs, curve=curve, a=a,
                  sigma=sigma)
    tree["rates"] = lambda m: alpha[m] + js * h
    return tree


class HWTree(dict):
    """A hw_tree: a dict (tree["Q"], tree["alpha"], ...) with attribute access (tree.Q) and the tree's zero-coupon
    price P(T) = sum(Q[T / dt]) (P(0, T) also accepted), for a T on the grid."""

    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError:
            raise AttributeError(name) from None

    def P(self, t, T=None):
        if T is not None:
            if abs(t) > 1e-12:
                raise ValueError("the tree gives P(0, T) only")
            t = T
        m = int(round(t / self["dt"]))
        if abs(m * self["dt"] - t) > 1e-9 or not 0 <= m < len(self["Q"]):
            raise ValueError(f"T = {t} is not on the tree grid (dt = {self['dt']}, {len(self['Q']) - 1} steps)")
        return float(np.sum(self["Q"][m]))


def hw_tree_swaption(tree, exercise_times, pay_times, coupons, payer=True, boundary=False):
    """European (one exercise time) or Bermudan swaption on a hw_tree, per unit notional. At an exercise time t_k the
    holder may enter the swap whose remaining payments are those strictly after t_k; payer exercise value =
    max(1 - sum c_i P(t_k,t_i,r_j), 0) (receiver: max(sum - 1, 0)) with P from hw_bond at the node rate r_j;
    backward induction V = max(continuation, exercise). Exercise times must sit on the tree grid (multiples of dt).
    Returns the price, or (price, [dict(time, j_star, r_star)]) with boundary=True. j_star is the lowest node
    (payer; the highest for a receiver) where exercise > continuation and exercise > 0, None if there is none.
    Co-terminal Bermudan from expiry T0: exercise_times = [T0] + pay_times[:-1] (pay_times[:-1] alone drops T0)."""
    dt, js, jmax = tree["dt"], tree["js"], tree["jmax"]
    curve, a, sigma = tree["curve"], tree["a"], tree["sigma"]
    sign = 1.0 if payer else -1.0
    steps = [int(round(t / dt)) for t in exercise_times]
    exercise = {}
    for m, tk in zip(steps, exercise_times):
        r = tree["rates"](m)
        bond = np.zeros(len(r))
        for t, c in zip(pay_times, coupons):
            if t > tk + 1e-9:
                bond += c * np.array([hw_bond(curve, a, sigma, tk, t, rj) for rj in r])
        exercise[m] = (np.maximum(sign * (1.0 - bond), 0.0), r)
    found = {}

    def mark(m, cont):
        ex, r = exercise[m]
        idx = np.where((ex > cont) & (ex > 0))[0]
        if len(idx):
            i = idx[0] if payer else idx[-1]
            found[m] = (int(js[i]), float(r[i]))
        else:
            found[m] = (None, None)

    last = max(steps)
    v = exercise[last][0].copy()
    mark(last, np.zeros_like(v))
    child = tree["k"] + jmax
    for m in range(last - 1, -1, -1):
        cont = tree["pu"] * v[child + 1] + tree["pm"] * v[child] + tree["pd"] * v[child - 1]
        v = np.exp(-tree["rates"](m) * dt) * cont
        if m in exercise:
            cont = v.copy()
            v = np.maximum(exercise[m][0], cont)
            mark(m, cont)
    price = float(v[jmax])
    if boundary:
        return price, [dict(time=t, j_star=found[m][0], r_star=found[m][1]) for m, t in zip(steps, exercise_times)]
    return price
