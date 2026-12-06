"""FX forwards and FX option deltas. Quotes are DOM per 1 unit of FOR (EURUSD = 1.10 means USD per EUR: DOM = USD,
FOR = EUR). Options are Garman-Kohlhagen: helpers.options.bs_price(S, K, T, r_dom, sigma, option, q=r_for) with
continuous rates; convert money-market rates first (helpers.fixed_income.zero_rate).
"""
from __future__ import annotations

import math

from scipy.optimize import brentq
from scipy.stats import norm

DELTA_TYPES = ("spot", "forward", "spot_premium_adjusted", "forward_premium_adjusted")


def fx_forward(spot, r_dom, r_for, t_dom, t_for, compounding):
    """Covered-interest-parity forward of the pair FOR/DOM, that is BASE/QUOTE: for EUR/USD, r_for is the EUR (base)
    rate and r_dom the USD (quote) rate; for USD/JPY, r_for is USD and r_dom is JPY. F = spot * DF_for / DF_dom, with
    DF = 1 / (1 + r t) for compounding="simple" (money-market rates; t_dom and t_for are the accrual fractions in each
    currency's day count, for example ACT/360 and ACT/365F) or exp(-r t) for "continuous". The higher-rate currency
    trades at a forward discount. Position legs of an FX forward with direction s (+1 buys the base, -1 sells it):
    +s * notional_base in the base currency and -s * notional_base * F in the quote currency; every value or P&L
    component carries the sign s."""
    if compounding == "simple":
        df_dom, df_for = 1 / (1 + r_dom * t_dom), 1 / (1 + r_for * t_for)
    elif compounding == "continuous":
        df_dom, df_for = math.exp(-r_dom * t_dom), math.exp(-r_for * t_for)
    else:
        raise ValueError("compounding must be 'simple' or 'continuous'")
    return spot * df_for / df_dom


def fx_implied_rate(spot, forward, r_known, t_dom, t_for, solve_for, compounding):
    """Rate implied by covered interest parity from spot and forward (the inverse of fx_forward): solve_for="dom"
    takes r_known as the foreign (base) rate and returns the domestic (quote) rate, solve_for="for" takes r_known as
    the domestic rate and returns the foreign rate, with the same compounding ("simple" money-market or "continuous")
    and accrual fractions t_dom, t_for as fx_forward. Returns the implied rate as a float."""
    if compounding not in ("simple", "continuous"):
        raise ValueError("compounding must be 'simple' or 'continuous'")
    if solve_for not in ("dom", "for"):
        raise ValueError('solve_for must be "dom" (r_known is the foreign rate) or "for" (r_known is the domestic rate)')
    if not (spot > 0 and forward > 0):
        raise ValueError("spot and forward must be positive")
    t_solve, t_known = (t_dom, t_for) if solve_for == "dom" else (t_for, t_dom)
    if t_solve <= 0:
        raise ValueError("the accrual fraction of the rate being solved for must be positive")
    df_known = 1 / (1 + r_known * t_known) if compounding == "simple" else math.exp(-r_known * t_known)
    # F = spot * DF_for / DF_dom
    df = spot * df_known / forward if solve_for == "dom" else forward * df_known / spot
    return float((1 / df - 1) / t_solve if compounding == "simple" else -math.log(df) / t_solve)


def _d1d2(S, K, T, r_dom, r_for, sigma):
    F = S * math.exp((r_dom - r_for) * T)
    sq = sigma * math.sqrt(T)
    d1 = (math.log(F / K) + 0.5 * sq * sq) / sq
    return F, d1, d1 - sq


def fx_delta(S, K, T, r_dom, r_for, sigma, option, delta_type):
    """Garman-Kohlhagen delta (continuous rates) by convention: "spot" w e^{-r_for T} N(w d1), "forward" w N(w d1),
    "spot_premium_adjusted" w e^{-r_for T} (K/F) N(w d2), "forward_premium_adjusted" w (K/F) N(w d2); w = +1 call,
    -1 put. Premium-adjusted deltas are for premiums paid in the foreign (FOR) currency."""
    if option not in ("call", "put"):
        raise ValueError("option must be 'call' or 'put'")
    w = 1 if option == "call" else -1
    F, d1, d2 = _d1d2(S, K, T, r_dom, r_for, sigma)
    df_for = math.exp(-r_for * T)
    if delta_type == "spot":
        return w * df_for * norm.cdf(w * d1)
    if delta_type == "forward":
        return w * norm.cdf(w * d1)
    if delta_type == "spot_premium_adjusted":
        return w * df_for * K / F * norm.cdf(w * d2)
    if delta_type == "forward_premium_adjusted":
        return w * K / F * norm.cdf(w * d2)
    raise ValueError(f"delta_type must be one of {DELTA_TYPES}")


def fx_strike_from_delta(delta, S, T, r_dom, r_for, sigma, option, delta_type):
    """Strike whose fx_delta equals `delta` (signed: negative for puts). Unadjusted deltas invert in closed form;
    premium-adjusted ones are solved numerically, and for a call, whose premium-adjusted delta is not monotone in K,
    the strike above the delta's maximum is returned (the market convention)."""
    if option not in ("call", "put"):
        raise ValueError("option must be 'call' or 'put'")
    w = 1 if option == "call" else -1
    F = S * math.exp((r_dom - r_for) * T)
    sq = sigma * math.sqrt(T)
    df_for = math.exp(-r_for * T)
    if delta_type in ("spot", "forward"):
        target = delta / df_for if delta_type == "spot" else delta
        p = w * target
        if not 0 < p < 1:
            raise ValueError("delta out of range for this option and convention")
        d1 = w * norm.ppf(p)
        return F * math.exp(-d1 * sq + 0.5 * sq * sq)
    if delta_type not in ("spot_premium_adjusted", "forward_premium_adjusted"):
        raise ValueError(f"delta_type must be one of {DELTA_TYPES}")
    f = lambda K: fx_delta(S, K, T, r_dom, r_for, sigma, option, delta_type) - delta  # noqa: E731
    if option == "put":  # monotone in K: |delta| rises with K
        lo, hi = F * math.exp(-10 * sq), F * math.exp(10 * sq)
        return brentq(f, lo, hi, xtol=1e-14 * F, maxiter=500)
    # call: delta rises from 0 (K -> 0) to a maximum at K_max, then falls to 0; take the branch K >= K_max
    from scipy.optimize import minimize_scalar
    res = minimize_scalar(lambda lk: -fx_delta(S, math.exp(lk), T, r_dom, r_for, sigma, "call", delta_type),
                          bounds=(math.log(F) - 10 * sq, math.log(F) + 10 * sq), method="bounded",
                          options={"xatol": 1e-12})
    k_max = math.exp(res.x)
    if delta > -res.fun:
        raise ValueError(f"premium-adjusted call delta cannot exceed {-res.fun:.6f}")
    return brentq(f, k_max, F * math.exp(10 * sq), xtol=1e-14 * F, maxiter=500)
