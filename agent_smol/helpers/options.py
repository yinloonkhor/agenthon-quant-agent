"""Closed-form option prices and Greeks, in the generalized Black-Scholes notation (Haug, "The Complete Guide to Option
Pricing Formulas"): spot S, strike K, time T in years, risk-free rate r and dividend yield q, both continuously
compounded, volatility sigma per year. Cost of carry b = r - q.

Every convention a task may set differently is an explicit argument: option is "call" or "put"; vega_unit is
"per_unit" (a change of 1.0 in sigma) or "per_percent" (a change of 0.01); theta_unit is "per_year",
"per_calendar_day" or "per_trading_day", with days_per_year stating the day count. Nothing is rescaled silently.
Inputs are scalars unless a function says it is vectorized.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.optimize import brentq
from scipy.stats import multivariate_normal, norm

N, n = norm.cdf, norm.pdf


def _sign(option: str) -> int:
    if option not in ("call", "put"):
        raise ValueError(f"option must be 'call' or 'put', not {option!r}")
    return 1 if option == "call" else -1


def _d1d2(S, K, T, b, sigma):
    sq = sigma * np.sqrt(T)
    d1 = (np.log(S / K) + (b + 0.5 * sigma**2) * T) / sq
    return d1, d1 - sq


def _limit(value, fwd, strike, disc, sq, phi):
    """At T = 0 or sigma = 0 the formula is 0/0; its limit is the discounted intrinsic value of the forward."""
    if np.all(sq > 0):
        return value
    intrinsic = disc * np.maximum(phi * (fwd - strike), 0.0)
    out = np.where(sq > 0, value, intrinsic)
    return out if np.ndim(out) else float(out)


def bs_price(S, K, T, r, sigma, option="call", q=0.0):
    """European option value (vectorized over arrays); at T = 0 or sigma = 0 it returns the limit, the discounted
    intrinsic value of the forward."""
    phi = _sign(option)
    b = r - q
    sq = sigma * np.sqrt(T)
    with np.errstate(divide="ignore", invalid="ignore"):
        d1, d2 = _d1d2(S, K, T, b, sigma)
        value = phi * (S * np.exp((b - r) * T) * N(phi * d1) - K * np.exp(-r * T) * N(phi * d2))
    return _limit(value, S * np.exp(b * T), K, np.exp(-r * T), sq, phi)


def bs_greeks(S, K, T, r, sigma, option="call", q=0.0, vega_unit="per_unit", theta_unit="per_year",
              days_per_year=None):
    """Price, delta, gamma, vega, theta (dV/dt, time passing) and rho of a European option (vectorized).

    days_per_year is required for a per-day theta (for example 365 for calendar days or 252 for trading days)."""
    phi = _sign(option)
    b = r - q
    d1, d2 = _d1d2(S, K, T, b, sigma)
    carry, disc = np.exp((b - r) * T), np.exp(-r * T)
    price = phi * (S * carry * N(phi * d1) - K * disc * N(phi * d2))
    delta = phi * carry * N(phi * d1)
    gamma = carry * n(d1) / (S * sigma * np.sqrt(T))
    vega = S * carry * n(d1) * np.sqrt(T)
    theta = (-S * carry * n(d1) * sigma / (2 * np.sqrt(T))
             - phi * (b - r) * S * carry * N(phi * d1) - phi * r * K * disc * N(phi * d2))
    rho = phi * K * T * disc * N(phi * d2)
    if vega_unit == "per_percent":
        vega = vega / 100.0
    elif vega_unit != "per_unit":
        raise ValueError("vega_unit must be 'per_unit' or 'per_percent'")
    if theta_unit in ("per_calendar_day", "per_trading_day"):
        if not days_per_year:
            raise ValueError(f"theta_unit={theta_unit!r} needs days_per_year (for example 365 or 252)")
        theta = theta / days_per_year
    elif theta_unit != "per_year":
        raise ValueError("theta_unit must be 'per_year', 'per_calendar_day' or 'per_trading_day'")
    return {"price": price, "delta": delta, "gamma": gamma, "vega": vega, "theta": theta, "rho": rho}


def implied_vol(price, S, K, T, r, option="call", q=0.0, lo=1e-9, hi=10.0, tol=1e-12):
    """Black-Scholes implied volatility by bracketing root search (vectorized: arrays or Series of prices, strikes,
    maturities or option types give an array). Returns nan where the price lies outside the no-arbitrage bounds (no
    volatility reproduces it). One root search per element, ~6 ms each: for thousands of quotes use the array bisection
    in skill volatility-surfaces (60 halvings of [1e-6, 5] with bs_price on whole arrays, ~0.2 s for 10k)."""
    if any(np.ndim(v) > 0 for v in (price, S, K, T, r, option, q)):  # 4_16: one root search per element
        parts = np.broadcast_arrays(*(np.asarray(v, dtype=object) for v in (price, S, K, T, r, option, q)))
        out = np.array([_implied_vol_one(float(p), float(s), float(k), float(t), float(rr), str(o), float(qq), lo,
                                         hi, tol) for p, s, k, t, rr, o, qq in zip(*(a.ravel() for a in parts))])
        return out.reshape(parts[0].shape)
    return _implied_vol_one(price, S, K, T, r, option, q, lo, hi, tol)


def _implied_vol_one(price, S, K, T, r, option, q, lo, hi, tol):
    phi = _sign(option)
    fwd_s, disc_k = S * math.exp(-q * T), K * math.exp(-r * T)
    lower = max(0.0, phi * (fwd_s - disc_k))
    upper = fwd_s if phi == 1 else disc_k
    if not lower < price < upper:
        return float("nan")
    f = lambda s: float(bs_price(S, K, T, r, s, option, q)) - price  # noqa: E731
    while f(hi) < 0 and hi < 1000:  # a very high volatility: widen the bracket
        hi *= 4
    if f(lo) > 0 or f(hi) < 0:
        return float("nan")
    return brentq(f, lo, hi, xtol=tol, rtol=tol, maxiter=500)


def black76(F, K, T, sigma, discount, option="call"):
    """Black (1976) value of an option on a forward or futures price F: discount * (F N(d1) - K N(d2)) for a call.
    For a caplet or floorlet multiply by notional and accrual, with T the time to the fixing and discount the
    discount factor to the payment date. At T = 0 or sigma = 0 it returns discount * max(F - K, 0) (call)."""
    phi = _sign(option)
    sq = sigma * np.sqrt(T)
    with np.errstate(divide="ignore", invalid="ignore"):
        d1 = (np.log(F / K) + 0.5 * sigma**2 * T) / sq
        value = discount * phi * (F * N(phi * d1) - K * N(phi * (d1 - sq)))
    return _limit(value, F, K, discount, sq, phi)


def cash_or_nothing(S, K, T, r, sigma, cash=1.0, option="call", q=0.0):
    """Pays `cash` if the option ends in the money."""
    phi = _sign(option)
    _, d2 = _d1d2(S, K, T, r - q, sigma)
    return cash * np.exp(-r * T) * N(phi * d2)


def asset_or_nothing(S, K, T, r, sigma, option="call", q=0.0):
    """Pays the asset if the option ends in the money."""
    phi = _sign(option)
    d1, _ = _d1d2(S, K, T, r - q, sigma)
    return S * np.exp(-q * T) * N(phi * d1)


def margrabe(S1, S2, T, sigma1, sigma2, rho, q1=0.0, q2=0.0):
    """Exchange option: the right to receive asset 1 and give asset 2 at T (Margrabe 1978)."""
    sigma = math.sqrt(sigma1**2 + sigma2**2 - 2 * rho * sigma1 * sigma2)
    sq = sigma * math.sqrt(T)
    d1 = (math.log(S1 / S2) + (q2 - q1 + 0.5 * sigma**2) * T) / sq
    return S1 * math.exp(-q1 * T) * N(d1) - S2 * math.exp(-q2 * T) * N(d1 - sq)


def kirk_spread(F1, F2, K, T, r, sigma1, sigma2, rho, option="call"):
    """Kirk (1995) approximation for an option on the spread F1 - F2 of two FUTURES or forward prices, strike K,
    discounted at exp(-r T); for spot inputs pass the forwards F_i = S_i * exp((r - q_i) T), not the spots.
    Returns the option value (a float)."""
    phi = _sign(option)
    w = F2 / (F2 + K)
    sigma = math.sqrt(sigma1**2 + (sigma2 * w) ** 2 - 2 * rho * sigma1 * sigma2 * w)
    F = F1 / (F2 + K)
    sq = sigma * math.sqrt(T)
    d1 = (math.log(F) + 0.5 * sigma**2 * T) / sq
    return math.exp(-r * T) * (F2 + K) * phi * (F * N(phi * d1) - N(phi * (d1 - sq)))


def _baw_critical(K, T, r, b, sigma, option):
    """Critical asset price above (call) or below (put) which immediate exercise is optimal (Haug's algorithm)."""
    M, NN = 2 * r / sigma**2, 2 * b / sigma**2
    sq = sigma * math.sqrt(T)
    if option == "call":
        q2u = (-(NN - 1) + math.sqrt((NN - 1) ** 2 + 4 * M)) / 2
        su = K / (1 - 1 / q2u)
        h2 = -(b * T + 2 * sq) * K / (su - K)
        si = K + (su - K) * (1 - math.exp(h2))
        q2 = _baw_q(T, r, b, sigma, "call")
        for _ in range(200):
            d1 = (math.log(si / K) + (b + sigma**2 / 2) * T) / sq
            rhs = float(bs_price(si, K, T, r, sigma, "call", r - b)) + (1 - math.exp((b - r) * T) * N(d1)) * si / q2
            if abs((si - K) - rhs) / K < 1e-10:
                break
            bi = math.exp((b - r) * T) * N(d1) * (1 - 1 / q2) + (1 - math.exp((b - r) * T) * n(d1) / sq) / q2
            si = (K + rhs - bi * si) / (1 - bi)
        else:
            raise ValueError("BAW Newton iteration did not converge")
        return si, q2
    q1u = (-(NN - 1) - math.sqrt((NN - 1) ** 2 + 4 * M)) / 2
    su = K / (1 - 1 / q1u)
    h1 = (b * T - 2 * sq) * K / (K - su)
    si = su + (K - su) * math.exp(h1)
    q1 = _baw_q(T, r, b, sigma, "put")
    for _ in range(200):
        d1 = (math.log(si / K) + (b + sigma**2 / 2) * T) / sq
        rhs = float(bs_price(si, K, T, r, sigma, "put", r - b)) - (1 - math.exp((b - r) * T) * N(-d1)) * si / q1
        if abs((K - si) - rhs) / K < 1e-10:
            break
        bi = -math.exp((b - r) * T) * N(-d1) * (1 - 1 / q1) - (1 + math.exp((b - r) * T) * n(-d1) / sq) / q1
        si = (K - rhs + bi * si) / (1 + bi)
    else:
        raise ValueError("BAW Newton iteration did not converge")
    return si, q1


def _baw_q(T, r, b, sigma, option):
    """BAW exponent q2 (call) or q1 (put); at r = 0 the factor M / (1 - e^{-rT}) takes its limit 2 / (sigma^2 T)."""
    NN = 2 * b / sigma**2
    m_over_k = 2 / (sigma**2 * T) if abs(r * T) < 1e-12 else (2 * r / sigma**2) / (1 - math.exp(-r * T))
    root = math.sqrt((NN - 1) ** 2 + 4 * m_over_k)
    return (-(NN - 1) + root) / 2 if option == "call" else (-(NN - 1) - root) / 2


def _baw_bracketed(K, T, r, b, sigma, option):
    """S* by a bracketing root search on the same BAW equation, used when Haug's Newton iteration fails."""
    qq = _baw_q(T, r, b, sigma, option)
    carry = math.exp((b - r) * T)
    sq = sigma * math.sqrt(T)

    def f(s):
        d1 = (math.log(s / K) + (b + sigma**2 / 2) * T) / sq
        if option == "call":
            return (s - K) - float(bs_price(s, K, T, r, sigma, "call", r - b)) - (1 - carry * N(d1)) * s / qq
        return (K - s) - float(bs_price(s, K, T, r, sigma, "put", r - b)) + (1 - carry * N(-d1)) * s / qq

    if option == "call":
        lo, hi = K * (1 + 1e-12), 2 * K
        while f(hi) < 0 and hi < 1e6 * K:
            hi *= 2
    else:
        lo, hi = K * 1e-6, K * (1 - 1e-12)
        while f(lo) < 0 and lo > 1e-12 * K:
            lo /= 2
    return brentq(f, lo, hi, xtol=1e-12 * K, maxiter=500), qq


def _baw_boundary(K, T, r, b, sigma, option):
    try:
        s, qq = _baw_critical(K, T, r, b, sigma, option)
        if s > 0 and math.isfinite(s) and ((option == "call" and s > K) or (option == "put" and s < K)):
            return s, qq
    except (ValueError, ZeroDivisionError, OverflowError):
        pass
    return _baw_bracketed(K, T, r, b, sigma, option)


def _no_early_exercise(option, r, b):
    """A call without a positive dividend yield (b >= r) and a put with r <= 0 are never exercised early."""
    return (option == "call" and b >= r) or (option == "put" and r <= 0)


def baw_critical_price(K, T, r, sigma, option="call", q=0.0):
    """Barone-Adesi and Whaley critical price S*: exercise immediately at or above it (call) or at or below it (put).
    Without early exercise (a call with q <= 0, a put with r <= 0) it is inf (call) or 0 (put)."""
    _sign(option)
    b = r - q
    if _no_early_exercise(option, r, b):
        return float("inf") if option == "call" else 0.0
    return float(_baw_boundary(K, T, r, b, sigma, option)[0])


def baw_american(S, K, T, r, sigma, option="call", q=0.0):
    """Barone-Adesi and Whaley (1987) quadratic approximation for an American option; the exercise boundary is
    baw_critical_price()."""
    _sign(option)
    b = r - q
    european = float(bs_price(S, K, T, r, sigma, option, q))
    if _no_early_exercise(option, r, b):
        return european
    s_star, qq = _baw_boundary(K, T, r, b, sigma, option)
    d1 = (math.log(s_star / K) + (b + sigma**2 / 2) * T) / (sigma * math.sqrt(T))
    if option == "call":
        if S >= s_star:
            return S - K
        a2 = (s_star / qq) * (1 - math.exp((b - r) * T) * N(d1))
        return european + a2 * (S / s_star) ** qq
    if S <= s_star:
        return K - S
    a1 = -(s_star / qq) * (1 - math.exp((b - r) * T) * N(-d1))
    return european + a1 * (S / s_star) ** qq


def _bvn(a, b, rho):
    """Standard bivariate normal probability P(X <= a, Y <= b) with correlation rho."""
    return float(multivariate_normal(mean=[0.0, 0.0], cov=[[1.0, rho], [rho, 1.0]]).cdf([a, b]))


_COMPOUND_KINDS = ("call_on_call", "put_on_call", "call_on_put", "put_on_put")


def geske_critical_price(K_outer, K_inner, T_outer, T_inner, r, sigma, kind, q=0.0):
    """Critical spot S* at T_outer where the inner option (strike K_inner, expiry T_inner) is worth exactly K_outer:
    a call_on_* is exercised above S* for an inner call and below it for an inner put."""
    if kind not in _COMPOUND_KINDS:
        raise ValueError(f"kind must be one of {_COMPOUND_KINDS}")
    if not T_inner > T_outer > 0:
        raise ValueError("need T_inner > T_outer > 0 (the inner option outlives the compound option)")
    inner = "call" if kind.endswith("call") else "put"
    f = lambda s: float(bs_price(s, K_inner, T_inner - T_outer, r, sigma, inner, q)) - K_outer  # noqa: E731
    lo, hi = 1e-8 * K_inner, 1e4 * K_inner
    if inner == "put" and f(lo) <= 0:
        return 0.0  # K_outer at or above the most the inner put can be worth: a call on it is never exercised
    while inner == "call" and f(hi) < 0 and hi < 1e12 * K_inner:
        hi *= 10
    return brentq(f, lo, hi, xtol=1e-12, maxiter=500)


def geske_compound(S, K_outer, K_inner, T_outer, T_inner, r, sigma, kind, q=0.0):
    """Geske (1979) compound option: at T_outer the holder may buy (call_on_*) or sell (put_on_*) for K_outer an inner
    European option with strike K_inner and expiry T_inner > T_outer. kind is call_on_call, put_on_call, call_on_put
    or put_on_put; the exercise boundary is geske_critical_price()."""
    b = r - q
    X1, X2, T1, T2 = K_inner, K_outer, T_outer, T_inner  # Haug's names below
    I = geske_critical_price(K_outer, K_inner, T_outer, T_inner, r, sigma, kind, q)
    if I == 0.0:  # the inner put never reaches K_outer: a call on it is worthless, a put on it always exercised
        if kind == "call_on_put":
            return 0.0
        return K_outer * math.exp(-r * T_outer) - float(bs_price(S, K_inner, T_inner, r, sigma, "put", q))
    rho = math.sqrt(T1 / T2)
    y1 = (math.log(S / I) + (b + sigma**2 / 2) * T1) / (sigma * math.sqrt(T1))
    y2 = y1 - sigma * math.sqrt(T1)
    z1 = (math.log(S / X1) + (b + sigma**2 / 2) * T2) / (sigma * math.sqrt(T2))
    z2 = z1 - sigma * math.sqrt(T2)
    s_c, x1_d, x2_d = S * math.exp((b - r) * T2), X1 * math.exp(-r * T2), X2 * math.exp(-r * T1)
    if kind == "call_on_call":
        return s_c * _bvn(z1, y1, rho) - x1_d * _bvn(z2, y2, rho) - x2_d * N(y2)
    if kind == "put_on_call":
        return x1_d * _bvn(z2, -y2, -rho) - s_c * _bvn(z1, -y1, -rho) + x2_d * N(-y2)
    if kind == "call_on_put":
        return x1_d * _bvn(-z2, -y2, rho) - s_c * _bvn(-z1, -y1, rho) - x2_d * N(-y2)
    return s_c * _bvn(-z1, y1, -rho) - x1_d * _bvn(-z2, y2, -rho) + x2_d * N(y2)


def _lookback_b(r, q):
    b = r - q
    if abs(b) < 1e-10:
        raise ValueError("these lookback formulas divide by the cost of carry b = r - q; b = 0 needs its limit form")
    return b


def lookback_floating(S, s_extreme, T, r, sigma, option="call", q=0.0):
    """Floating-strike lookback, continuous monitoring (Goldman, Sosin and Gatto 1979): a call pays S_T - min, a put
    max - S_T, with s_extreme the running minimum (call, <= S) or maximum (put, >= S) so far (S at inception); needs
    r != q."""
    phi = _sign(option)
    if (phi == 1 and s_extreme > S) or (phi == -1 and s_extreme < S):
        raise ValueError("s_extreme must be the running minimum (call, <= S) or maximum (put, >= S)")
    b = _lookback_b(r, q)
    sq = sigma * math.sqrt(T)
    a1 = (math.log(S / s_extreme) + (b + sigma**2 / 2) * T) / sq
    a2 = a1 - sq
    k = sigma**2 / (2 * b)
    power = (S / s_extreme) ** (-2 * b / sigma**2)
    if phi == 1:
        return (S * math.exp((b - r) * T) * N(a1) - s_extreme * math.exp(-r * T) * N(a2)
                + S * math.exp(-r * T) * k * (power * N(-a1 + 2 * b * math.sqrt(T) / sigma) - math.exp(b * T) * N(-a1)))
    return (s_extreme * math.exp(-r * T) * N(-a2) - S * math.exp((b - r) * T) * N(-a1)
            + S * math.exp(-r * T) * k * (-power * N(a1 - 2 * b * math.sqrt(T) / sigma) + math.exp(b * T) * N(a1)))


def lookback_fixed(S, K, s_extreme, T, r, sigma, option="call", q=0.0):
    """Fixed-strike lookback, continuous monitoring (Conze and Viswanathan 1991): a call pays max - K, a put K - min,
    with s_extreme the running maximum (call, >= S) or minimum (put, <= S) so far (S at inception); needs r != q."""
    phi = _sign(option)
    if (phi == 1 and s_extreme < S) or (phi == -1 and s_extreme > S):
        raise ValueError("s_extreme must be the running maximum (call, >= S) or minimum (put, <= S)")
    b = _lookback_b(r, q)
    sq = sigma * math.sqrt(T)
    k = sigma**2 / (2 * b)
    shift = 2 * b * math.sqrt(T) / sigma
    if phi == 1:
        level = max(K, s_extreme)
        d1 = (math.log(S / level) + (b + sigma**2 / 2) * T) / sq
        d2 = d1 - sq
        tail = S * math.exp(-r * T) * k * (-(S / level) ** (-2 * b / sigma**2) * N(d1 - shift) + math.exp(b * T) * N(d1))
        if K > s_extreme:
            return S * math.exp((b - r) * T) * N(d1) - K * math.exp(-r * T) * N(d2) + tail
        return (math.exp(-r * T) * (s_extreme - K) + S * math.exp((b - r) * T) * N(d1)
                - s_extreme * math.exp(-r * T) * N(d2) + tail)
    level = min(K, s_extreme)
    d1 = (math.log(S / level) + (b + sigma**2 / 2) * T) / sq
    d2 = d1 - sq
    tail = S * math.exp(-r * T) * k * ((S / level) ** (-2 * b / sigma**2) * N(-d1 + shift) - math.exp(b * T) * N(-d1))
    if K < s_extreme:
        return K * math.exp(-r * T) * N(-d2) - S * math.exp((b - r) * T) * N(-d1) + tail
    return (math.exp(-r * T) * (K - s_extreme) - S * math.exp((b - r) * T) * N(-d1)
            + s_extreme * math.exp(-r * T) * N(-d2) + tail)


def forward_start(S, alpha, t_start, T, r, sigma, option="call", q=0.0):
    """Forward-start option (Rubinstein 1990): starts at t_start with strike alpha * S(t_start), expires at T.
    A cliquet is a sum of these over its reset dates. q enters twice: S e^{-q t_start} and q inside the unit
    Black-Scholes price over (t_start, T); q=0 inside overprices each period."""
    _sign(option)
    unit = float(bs_price(1.0, alpha, T - t_start, r, sigma, option, q))
    return S * math.exp(-q * t_start) * unit


BGK_BETA = 0.5825971579390106  # -zeta(1/2) / sqrt(2 pi), Broadie, Glasserman and Kou (1997)


def discrete_barrier_shift(H, sigma, dt, direction):
    """Barrier to use in a continuous-monitoring formula for a barrier checked every dt years (Broadie, Glasserman and
    Kou): H exp(+0.5826 sigma sqrt(dt)) for direction="up", H exp(-0.5826 sigma sqrt(dt)) for "down"."""
    if direction not in ("up", "down"):
        raise ValueError("direction must be 'up' or 'down'")
    return H * math.exp((1 if direction == "up" else -1) * BGK_BETA * sigma * math.sqrt(dt))


def _region_integrals(lo, hi, m, v):
    """For X ~ N(m, v): P(lo < X < hi) and E[e^X 1{lo < X < hi}]."""
    sd = math.sqrt(v)
    prob = N((hi - m) / sd) - N((lo - m) / sd)
    expo = math.exp(m + v / 2) * (N((hi - m - v) / sd) - N((lo - m - v) / sd))
    return prob, expo


def binary_barrier(S, K, H, T, r, sigma, kind, payoff, option, q=0.0, cash=1.0):
    """Binary barrier option paid at expiry, continuous monitoring: payoff "cash" (pays `cash`) or "asset" (pays S_T)
    if S_T ends above K (option="call"), below K ("put") or anywhere ("none", then K is ignored), and the barrier H was
    hit ("down_in", "up_in") or never hit ("down_out", "up_out"). An already-breached barrier makes "in" a plain
    digital and "out" worth 0. For a payment at the moment of the hit use one_touch."""
    if kind not in ("down_in", "down_out", "up_in", "up_out"):
        raise ValueError("kind must be down_in, down_out, up_in or up_out")
    if payoff not in ("cash", "asset"):
        raise ValueError("payoff must be 'cash' or 'asset'")
    if option not in ("call", "put", "none"):
        raise ValueError("option must be 'call', 'put' or 'none'")
    down, knock_in = kind.startswith("down"), kind.endswith("in")
    b, v = r - q, sigma**2 * T
    nu = b - sigma**2 / 2  # drift of ln S under the pricing measure
    k = math.log(K / S) if option != "none" else None
    lo = k if option == "call" else -math.inf
    hi = k if option == "put" else math.inf

    def value(lo_, hi_, reflected):
        if hi_ <= lo_:
            return 0.0
        h = math.log(H / S)
        m = (2 * h if reflected else 0.0) + nu * T
        prob, expo = _region_integrals(lo_, hi_, m, v)
        amount = cash * prob if payoff == "cash" else S * expo
        return math.exp(-r * T) * amount * (math.exp(2 * nu * h / sigma**2) if reflected else 1.0)

    vanilla = value(lo, hi, False)
    breached = (down and S <= H) or (not down and S >= H)
    if breached:
        return vanilla if knock_in else 0.0
    h = math.log(H / S)
    lo_o, hi_o = (max(lo, h), hi) if down else (lo, min(hi, h))  # paths that end on the surviving side of H
    out = value(lo_o, hi_o, False) - value(lo_o, hi_o, True)  # minus the paths that touched H (reflection)
    return vanilla - out if knock_in else out


def one_touch(S, H, T, r, sigma, pay, q=0.0, cash=1.0):
    """One-touch paying `cash` if S touches H before T (from below if H > S, from above if H < S), continuous
    monitoring: pay="at_hit" pays at the touch (Haug's A5 term), pay="at_expiry" pays at T. A no-touch is worth
    cash * exp(-r T) - one_touch(..., pay="at_expiry")."""
    if pay == "at_expiry":
        return binary_barrier(S, S, H, T, r, sigma, "down_in" if H < S else "up_in", "cash", "none", q, cash)
    if pay != "at_hit":
        raise ValueError("pay must be 'at_hit' or 'at_expiry'")
    if H == S:  # touching now: paid now
        return cash
    eta = 1 if H < S else -1
    b = r - q
    sq = sigma * math.sqrt(T)
    mu = (b - sigma**2 / 2) / sigma**2
    disc = mu**2 + 2 * r / sigma**2
    if disc < 0:  # negative rates: the closed form needs a complex lambda; integrate e^{-rt} x first-passage density
        from scipy.integrate import quad
        a, nu = math.log(H / S), b - sigma**2 / 2
        dens = lambda t: abs(a) / (sigma * math.sqrt(2 * math.pi * t**3)) * math.exp(-((a - nu * t) ** 2) / (2 * sigma**2 * t))  # noqa: E731
        return cash * quad(lambda t: math.exp(-r * t) * dens(t), 0.0, T, epsabs=1e-13, epsrel=1e-11, limit=500)[0]
    lam = math.sqrt(disc)
    z = math.log(H / S) / sq + lam * sq
    return cash * ((H / S) ** (mu + lam) * N(eta * z) + (H / S) ** (mu - lam) * N(eta * z - 2 * eta * lam * sq))


def simple_chooser(S, K, t_choose, T, r, sigma, q=0.0):
    """Simple chooser (Rubinstein 1991): at t_choose the holder picks a European call or put, both with strike K and
    expiry T. Equals a call (K, T) plus exp(-q (T - t_choose)) units of a put with strike K exp(-(r - q)(T - t_choose))
    and expiry t_choose."""
    if not 0 < t_choose <= T:
        raise ValueError("need 0 < t_choose <= T")
    b = r - q
    d = (math.log(S / K) + (b + sigma**2 / 2) * T) / (sigma * math.sqrt(T))
    y = (math.log(S / K) + b * T + sigma**2 * t_choose / 2) / (sigma * math.sqrt(t_choose))
    carry, disc = S * math.exp((b - r) * T), K * math.exp(-r * T)
    return (carry * N(d) - disc * N(d - sigma * math.sqrt(T))
            - carry * N(-y) + disc * N(-y + sigma * math.sqrt(t_choose)))


def crr_binomial(S, K, T, r, sigma, n_steps, option, exercise, q=0.0):
    """Cox-Ross-Rubinstein binomial tree: u = exp(sigma sqrt(dt)), d = 1/u, p = (exp((r - q) dt) - d) / (u - d),
    discounting exp(-r dt) per step; exercise "european" or "american" (early exercise checked at every node).
    Converges to Black-Scholes at rate about 1/n_steps, oscillating between odd and even n_steps."""
    phi = _sign(option)
    if exercise not in ("european", "american"):
        raise ValueError("exercise must be 'european' or 'american'")
    dt = T / n_steps
    u = math.exp(sigma * math.sqrt(dt))
    d = 1.0 / u
    p = (math.exp((r - q) * dt) - d) / (u - d)
    if not 0 < p < 1:
        raise ValueError(f"risk-neutral probability {p} outside (0, 1): use more steps")
    disc = math.exp(-r * dt)
    j = np.arange(n_steps + 1)
    prices = S * u ** (n_steps - 2 * j)
    values = np.maximum(phi * (prices - K), 0.0)
    for step in range(n_steps - 1, -1, -1):
        values = disc * (p * values[:-1] + (1 - p) * values[1:])
        if exercise == "american":
            prices = S * u ** (step - 2 * np.arange(step + 1))
            values = np.maximum(values, phi * (prices - K))
    return float(values[0])


def barrier(S, K, H, T, r, sigma, kind, option="call", q=0.0, rebate=0.0, out_rebate="at_hit"):
    """Standard single-barrier option, vanilla payoff max(S_T - K, 0) or max(K - S_T, 0) (for a cash-or-nothing or
    asset-or-nothing barrier digital use binary_barrier), continuous monitoring (Reiner and Rubinstein 1991, as in Haug; for a barrier
    checked daily see discrete_barrier_shift), kind "down_in", "down_out", "up_in" or "up_out"; an "in" option's rebate
    is paid at expiry if never knocked in, an "out" option's at the hit (out_rebate="at_hit") or at expiry
    ("at_expiry"). If the barrier is already breached, an "out" option is worth its rebate (at_hit: paid now;
    at_expiry: discounted) and an "in" option the vanilla."""
    phi = _sign(option)
    if kind not in ("down_in", "down_out", "up_in", "up_out"):
        raise ValueError("kind must be down_in, down_out, up_in or up_out")
    if out_rebate not in ("at_hit", "at_expiry"):
        raise ValueError("out_rebate must be 'at_hit' or 'at_expiry'")
    down, knock_in = kind.startswith("down"), kind.endswith("in")
    if (down and S <= H) or (not down and S >= H):  # already touched
        if knock_in:
            return float(bs_price(S, K, T, r, sigma, option, q))
        return rebate if out_rebate == "at_hit" else rebate * math.exp(-r * T)
    b = r - q
    eta = 1 if down else -1
    sq = sigma * math.sqrt(T)
    mu = (b - sigma**2 / 2) / sigma**2
    x1 = math.log(S / K) / sq + (1 + mu) * sq
    x2 = math.log(S / H) / sq + (1 + mu) * sq
    y1 = math.log(H**2 / (S * K)) / sq + (1 + mu) * sq
    y2 = math.log(H / S) / sq + (1 + mu) * sq
    carry, disc = math.exp((b - r) * T), math.exp(-r * T)
    A = phi * S * carry * N(phi * x1) - phi * K * disc * N(phi * x1 - phi * sq)
    B = phi * S * carry * N(phi * x2) - phi * K * disc * N(phi * x2 - phi * sq)
    C = (phi * S * carry * (H / S) ** (2 * (mu + 1)) * N(eta * y1)
         - phi * K * disc * (H / S) ** (2 * mu) * N(eta * y1 - eta * sq))
    D = (phi * S * carry * (H / S) ** (2 * (mu + 1)) * N(eta * y2)
         - phi * K * disc * (H / S) ** (2 * mu) * N(eta * y2 - eta * sq))
    E = rebate * disc * (N(eta * x2 - eta * sq) - (H / S) ** (2 * mu) * N(eta * y2 - eta * sq))
    # Haug's F term is a one-touch paying the rebate at the hit (one_touch also handles negative rates)
    F = 0.0 if rebate == 0 else one_touch(S, H, T, r, sigma, out_rebate, q, rebate)
    above = K > H
    table = {
        ("down_in", 1): (C + E) if above else (A - B + D + E),
        ("up_in", 1): (A + E) if above else (B - C + D + E),
        ("down_in", -1): (B - C + D + E) if above else (A + E),
        ("up_in", -1): (A - B + D + E) if above else (C + E),
        ("down_out", 1): (A - C + F) if above else (B - D + F),
        ("up_out", 1): F if above else (A - B + C - D + F),
        ("down_out", -1): (A - B + C - D + F) if above else F,
        ("up_out", -1): (B - D + F) if above else (A - C + F),
    }
    return table[(kind, phi)]


def parity_forward(call_mid, put_mid, strike, discount, call_bid=None, call_ask=None, put_bid=None, put_ask=None):
    """Forward implied by put-call parity, F = K + (C - P) / D with D the discount factor to expiry (vectorized).
    With all four quotes, the executable bounds: buying the synthetic forward (buy call, sell put) costs
    call_ask - put_bid, so forward_ask = K + (call_ask - put_bid) / D; selling it receives call_bid - put_ask, so
    forward_bid = K + (call_bid - put_ask) / D. Returns a dict with forward, forward_bid and forward_ask (both None
    when no bid/ask quotes are given)."""
    K, D = np.asarray(strike, float), np.asarray(discount, float)
    if np.any(D <= 0):
        raise ValueError("discount must be a positive discount factor such as exp(-r T), not a rate")
    out = {"forward": K + (np.asarray(call_mid, float) - np.asarray(put_mid, float)) / D,
           "forward_bid": None, "forward_ask": None}
    quotes = (call_bid, call_ask, put_bid, put_ask)
    if any(x is not None for x in quotes):
        if any(x is None for x in quotes):
            raise ValueError("give all four of call_bid, call_ask, put_bid, put_ask, or none of them")
        cb, ca, pb, pa = (np.asarray(x, float) for x in quotes)
        out["forward_bid"] = K + (cb - pa) / D
        out["forward_ask"] = K + (ca - pb) / D
    for key, val in out.items():
        if val is not None and np.ndim(val) == 0:
            out[key] = float(val)
    return out


def otm_side(strikes, forward, at_forward="call"):
    """Out-of-the-money option type per strike: "put" for K < F, "call" for K > F, and at K == F exactly the
    at_forward argument ("call", "put" or "both"). Returns a numpy array of strings (a str for a scalar strike)."""
    if at_forward not in ("call", "put", "both"):
        raise ValueError("at_forward must be 'call', 'put' or 'both' (the side used when the strike equals F)")
    K = np.asarray(strikes, float)
    F = np.asarray(forward, float)
    if np.isnan(K).any() or np.isnan(F).any():
        raise ValueError("strikes or forward contain NaN")
    out = np.where(K < F, "put", np.where(K > F, "call", at_forward)).astype(object)
    return str(out.item()) if np.ndim(out) == 0 else out


# ---------------------------------------------------------------- finite differences (5_6)

def _psor(rhs, a, diag, c, x, g, omega, tol, max_iter):
    """Projected SOR for diag x_j - a_j x_{j-1} - c_j x_{j+1} = rhs_j with x >= g, in red-black order (each half-sweep
    is one vectorized update; the fixed point is the same as the node-by-node sweep's). Returns (x, iterations)."""
    m = len(x)
    xp = np.zeros(m + 2)
    xp[1:-1] = x
    halves = (np.arange(0, m, 2), np.arange(1, m, 2))
    parts = [(idx, rhs[idx], a[idx], c[idx], diag[idx], g[idx]) for idx in halves]
    for it in range(1, max_iter + 1):
        err = 0.0
        for idx, rh, aa, cc, dd, gg in parts:
            old = xp[idx + 1]
            y = (rh + aa * xp[idx] + cc * xp[idx + 2]) / dd
            new = np.maximum(gg, old + omega * (y - old))
            err += float(np.dot(new - old, new - old))
            xp[idx + 1] = new
        if err < tol * tol:
            return xp[1:-1], it
    return xp[1:-1], -max_iter


def fd_crank_nicolson(S0, K, T, r, sigma, option="put", american=True, n_s=200, n_t=200, s_max=None, q=0.0,
                      dividends=None, omega=1.3, tol=1e-8, max_iter=10000):
    """Black-Scholes finite differences by Crank-Nicolson with PSOR for American early exercise; grid rows = S nodes
    0..s_max, columns = times 0..T (column 0 is today); a cash dividend (time, amount) is the jump
    V(S, t_d-) = V(max(S - D, 0), t_d+), then max with the payoff for an American; discounted-payoff Dirichlet
    boundaries. Returns a dict with price (interpolated at S0), delta, gamma, theta (per year), S, t, grid
    (n_s+1 by n_t+1), payoff and psor_iterations.

    Boundaries: put V(0) = K (American) or K e^{-r tau}, V(s_max) = 0; call V(0) = 0, V(s_max) = s_max e^{-q tau} -
    K e^{-r tau} (at least s_max - K for an American). A dividend is applied at the nearest time step. s_max defaults
    to 3 * max(S0, K); put K on a node for second-order convergence. PSOR runs in red-black order (vectorized; a
    200 x 200 grid takes well under a second) and prints a note if a step hits max_iter. Table:
    pd.DataFrame(res["grid"], index=res["S"], columns=res["t"]) (rows are S); exercise_boundary(res) gives S*(t)."""
    from scipy.linalg import solve_banded

    phi = _sign(option)
    s_max = float(3 * max(S0, K) if s_max is None else s_max)
    if not 0 < S0 < s_max:
        raise ValueError(f"S0 = {S0} must lie inside (0, s_max = {s_max})")
    dS, dt = s_max / n_s, T / n_t
    S = np.linspace(0.0, s_max, n_s + 1)
    t = np.linspace(0.0, T, n_t + 1)
    payoff = np.maximum(phi * (S - K), 0.0)
    i = np.arange(1, n_s)
    a = 0.25 * dt * (sigma**2 * i**2 - (r - q) * i)
    b = -0.5 * dt * (sigma**2 * i**2 + r)
    c = 0.25 * dt * (sigma**2 * i**2 + (r - q) * i)
    diag = 1.0 - b
    banded = np.zeros((3, n_s - 1))
    banded[0, 1:], banded[1, :], banded[2, :-1] = -c[:-1], diag, -a[1:]
    jumps: dict[int, float] = {}
    for td, amount in dividends or ():
        if 0 < td < T:
            step = int(round(td / dt))
            jumps[step] = jumps.get(step, 0.0) + float(amount)

    def edges(tau):
        if phi < 0:
            return (K if american else K * math.exp(-r * tau)), 0.0
        far = s_max * math.exp(-q * tau) - K * math.exp(-r * tau)
        return 0.0, (max(far, s_max - K) if american else far)

    grid = np.empty((n_s + 1, n_t + 1))
    V = payoff.copy()
    grid[:, n_t] = V
    total, capped = 0, 0
    for n in range(n_t - 1, -1, -1):
        lo, hi = edges(T - n * dt)
        rhs = a * V[:-2] + (1 + b) * V[1:-1] + c * V[2:]  # the old boundary values are in here already
        rhs[0] += a[0] * lo  # the new ones: adding the old ones again biases a call by about 0.03 at s_max = 3K
        rhs[-1] += c[-1] * hi
        if american:
            inner, its = _psor(rhs, a, diag, c, np.maximum(V[1:-1], payoff[1:-1]), payoff[1:-1], omega, tol, max_iter)
            capped += its < 0
            total += abs(its)
        else:
            inner = solve_banded((1, 1), banded, rhs)
        V = np.concatenate(([lo], inner, [hi]))
        if n in jumps:
            V = np.interp(np.maximum(S - jumps[n], 0.0), S, V)
            if american:
                V = np.maximum(V, payoff)
        grid[:, n] = V
    if capped:
        print(f"fd_crank_nicolson: PSOR hit max_iter={max_iter} in {capped} of {n_t} steps (raise it or check omega)")
    first = grid[:, 0]
    delta_nodes = np.gradient(first, dS)
    gamma_nodes = np.zeros_like(first)
    gamma_nodes[1:-1] = (first[2:] - 2 * first[1:-1] + first[:-2]) / dS**2
    return {"price": float(np.interp(S0, S, first)), "delta": float(np.interp(S0, S, delta_nodes)),
            "gamma": float(np.interp(S0, S, gamma_nodes)),
            "theta": float(np.interp(S0, S, (grid[:, 1] - grid[:, 0]) / dt)),
            "S": S, "t": t, "grid": grid, "payoff": payoff, "option": option, "american": american,
            "psor_iterations": total}


def exercise_boundary(res, tol=1e-6, empty=0.0):
    """Early-exercise boundary S*(t) of a fd_crank_nicolson result; per time step the largest S (put) or smallest S
    (call) with |V - payoff| < tol, searched only where payoff > 0 (never the out-of-the-money nodes, where
    V = payoff = 0); `empty` where no node qualifies. Returns a DataFrame with columns t and S_star."""
    import pandas as pd

    S, grid, payoff = res["S"], res["grid"], res["payoff"]
    hit = (np.abs(grid - payoff[:, None]) < tol) & (payoff[:, None] > 0)
    any_hit = hit.any(axis=0)
    if res["option"] == "put":
        idx = len(S) - 1 - np.argmax(hit[::-1], axis=0)
    else:
        idx = np.argmax(hit, axis=0)
    return pd.DataFrame({"t": res["t"], "S_star": np.where(any_hit, S[idx], empty)})


def svi_raw(k, a, b, rho, m, s):
    """Raw SVI total implied variance w(k) = a + b (rho (k - m) + sqrt((k - m)^2 + s^2)) at log-moneyness k (vectorized)."""
    k = np.asarray(k, dtype=float)
    return a + b * (rho * (k - m) + np.sqrt((k - m) ** 2 + s**2))


def svi_fit(k, w, weights=None, bounds=None, n_starts=12, seed=0):
    """Least-squares raw SVI fit of total implied variance w = iv^2 T at log-moneyness k = ln(K/F) (one expiry):
    scipy.optimize.minimize L-BFGS-B over (a, b, rho, m, s) from several starts, keeping the lowest error. Default
    bounds (the task's bounds win): a in [1e-6, max(w)] (a > 0, never 0), b in [1e-4, 1], rho in [-0.999, 0.999],
    m in [min(k) - 0.5, max(k) + 0.5], s in [1e-3, 1]. weights scale each squared error. Returns a dict a, b, rho, m,
    sigma (= s), rmse (unweighted RMSE of w) and min_w (a + b s sqrt(1 - rho^2), >= 0 for a valid smile)."""
    from scipy.optimize import minimize

    k, w = np.asarray(k, dtype=float), np.asarray(w, dtype=float)
    wt = np.ones_like(w) if weights is None else np.asarray(weights, dtype=float)
    if bounds is None:
        bounds = [(1e-6, max(float(w.max()), 2e-6)), (1e-4, 1.0), (-0.999, 0.999),
                  (float(k.min()) - 0.5, float(k.max()) + 0.5), (1e-3, 1.0)]

    def loss(p):
        return float(np.sum(wt * (svi_raw(k, *p) - w) ** 2))

    rng = np.random.default_rng(seed)
    lo, hi = np.array([b[0] for b in bounds], float), np.array([b[1] for b in bounds], float)
    starts = [np.clip([0.5 * w.min(), 0.1, -0.5, float(k[np.argmin(w)]), 0.1], lo, hi)]
    starts += [lo + (hi - lo) * rng.random(5) for _ in range(max(n_starts - 1, 0))]
    best = None
    for x0 in starts:
        res = minimize(loss, x0, method="L-BFGS-B", bounds=bounds)
        if best is None or res.fun < best.fun:
            best = res
    a, b, rho, m, s = (float(v) for v in best.x)
    rmse = float(np.sqrt(np.mean((svi_raw(k, a, b, rho, m, s) - w) ** 2)))
    return {"a": a, "b": b, "rho": rho, "m": m, "sigma": s, "rmse": rmse, "min_w": a + b * s * math.sqrt(1 - rho**2)}
