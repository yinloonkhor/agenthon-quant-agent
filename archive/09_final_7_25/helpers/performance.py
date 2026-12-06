"""Backtest performance statistics. Tasks define these differently, so every choice is an argument without a default:
arithmetic (mean x periods) or geometric (compounded) annual return, the ddof of the volatility, the risk-free rate,
whether the wealth path starts at 1.0 before the first return, and the sign of the drawdown.

Inputs are per-period returns (simple unless kind="log"), with NaN not allowed: clean first.
Calmar = annualized_return / max_drawdown(..., sign="positive") as most tasks define it.
"""
from __future__ import annotations

import numpy as np


def _returns(x):
    a = np.asarray(x, dtype=float)
    if a.ndim != 1 or len(a) == 0:
        raise ValueError("returns must be a non-empty one-dimensional array")
    if np.isnan(a).any():
        raise ValueError("returns contain NaN: clean the input returns per asset (the task's rule, else fillna(0) or "
                         "ffill) before forming portfolio returns; never nan_to_num the portfolio series (one NaN "
                         "asset then zeroes the whole day)")
    return a


def wealth(returns, kind, include_start):
    """Wealth path from returns: cumprod(1 + r) for kind="simple", exp(cumsum(r)) for kind="log". With
    include_start=True the path begins with W_0 = 1.0 (one element longer than the returns)."""
    r = _returns(returns)
    if kind == "simple":
        w = np.cumprod(1.0 + r)
    elif kind == "log":
        w = np.exp(np.cumsum(r))
    else:
        raise ValueError("kind must be 'simple' or 'log'")
    return np.concatenate([[1.0], w]) if include_start else w


def drawdowns(returns, kind, include_start):
    """Drawdown path W_t / max_{s<=t} W_s - 1 (zero or negative), on the wealth path defined by wealth()."""
    w = wealth(returns, kind, include_start)
    return w / np.maximum.accumulate(w) - 1.0


def max_drawdown(returns, kind, include_start, sign):
    """Largest peak-to-trough decline max((peak - W) / peak) of wealth(returns, kind, include_start), as a magnitude
    (sign="positive": 0.25 for a 25% fall) or as min(W / peak - 1) (sign="negative": -0.25). include_start=True counts a fall below the starting 1.0;
    False starts the path at 1 + r_1 (as cumprod(1 + r) does), which differs when the first return is negative."""
    dd = float(drawdowns(returns, kind, include_start).min())
    if sign == "positive":
        return -dd if dd < 0 else 0.0
    if sign == "negative":
        return dd
    raise ValueError("sign must be 'positive' or 'negative'")


def annualized_return(returns, periods_per_year, method, dates=None):
    """Annualized return with method="arithmetic" (mean(r) * periods_per_year), "geometric" (prod(1 + r) **
    (periods_per_year / n) - 1, simple returns), "log_to_simple" (exp(mean(r) * periods_per_year) - 1, log returns) or
    "calendar" (prod(1 + r) ** (365.25 / days) - 1, days from the first to the last of dates, the period-end dates of
    r; pass the date before the first return as dates[0] if the task counts from it, periods_per_year is ignored).
    On log returns "arithmetic" gives the annualized log return."""
    r = _returns(returns)
    if method == "calendar":
        if dates is None or len(dates) < 2:
            raise ValueError("method='calendar' needs dates (at least two)")
        import pandas as pd
        d = pd.to_datetime(pd.Series(list(dates)))
        days = (d.iloc[-1] - d.iloc[0]).total_seconds() / 86400.0
        if days <= 0:
            raise ValueError("dates must span a positive number of days")
        return float(np.prod(1.0 + r) ** (365.25 / days) - 1.0)
    if method == "arithmetic":
        return float(r.mean() * periods_per_year)
    if method == "geometric":
        return float(np.prod(1.0 + r) ** (periods_per_year / len(r)) - 1.0)
    if method == "log_to_simple":
        return float(np.exp(r.mean() * periods_per_year) - 1.0)
    raise ValueError("method must be 'arithmetic', 'geometric', 'log_to_simple' or 'calendar'")


def annualized_volatility(returns, periods_per_year, ddof):
    """std(r, ddof) * sqrt(periods_per_year); ddof=1 is the sample std (pandas default), 0 numpy's default."""
    r = _returns(returns)
    return float(np.std(r, ddof=ddof) * np.sqrt(periods_per_year))


def _undefined(on_zero, what):
    if on_zero == "zero":
        return 0.0
    if on_zero == "nan":
        return float("nan")
    if on_zero == "raise":
        raise ValueError(f"{what}: the ratio is undefined; pass on_zero='zero' or 'nan' if the task says what to report")
    raise ValueError("on_zero must be 'raise', 'zero' or 'nan'")


def sharpe_ratio(returns, periods_per_year, ddof, return_method, rf_annual, on_zero="raise"):
    """(annualized_return(returns, periods_per_year, return_method) - rf_annual) / annualized_volatility(returns,
    periods_per_year, ddof). With return_method="arithmetic" and rf_annual=0 this is mean / std * sqrt(periods).
    on_zero is what to return for zero volatility: "raise", "zero" or "nan", as the task says."""
    vol = annualized_volatility(returns, periods_per_year, ddof)
    if vol == 0:
        return _undefined(on_zero, "zero volatility")
    return (annualized_return(returns, periods_per_year, return_method) - rf_annual) / vol


def downside_deviation(returns, target, denominator):
    """Per-period downside deviation below `target` (a per-period return): sqrt(sum(min(r - target, 0)^2) / N) with
    N = all periods for denominator="all_periods" (Sortino's definition) or N = periods below target for
    "below_target"."""
    r = _returns(returns)
    short = np.minimum(r - target, 0.0)
    if denominator == "all_periods":
        n = len(r)
    elif denominator == "below_target":
        n = int((r < target).sum())
        if n == 0:
            return 0.0
    else:
        raise ValueError("denominator must be 'all_periods' or 'below_target'")
    return float(np.sqrt(np.sum(short**2) / n))


def sortino_ratio(returns, periods_per_year, target, denominator, return_method, on_zero="raise"):
    """(annualized_return - target * periods_per_year) / (downside_deviation(returns, target, denominator) *
    sqrt(periods_per_year)), with target a per-period minimum acceptable return (often 0); on_zero as in
    sharpe_ratio, for a zero downside deviation."""
    dd = downside_deviation(returns, target, denominator)
    if dd == 0:
        return _undefined(on_zero, "no return below target")
    return (annualized_return(returns, periods_per_year, return_method) - target * periods_per_year) / (
        dd * np.sqrt(periods_per_year))


def turnover(w_new, w_old, halve):
    """Turnover between two weight vectors: sum(|w_new - w_old|), times 0.5 when halve=True. Tasks disagree on which
    one they call "one-way", so follow the formula they print. pandas Series are aligned on their index (a name
    missing on one side has weight 0); w_old=None means starting from cash (all zeros)."""
    try:
        import pandas as pd
    except ImportError:  # pragma: no cover
        pd = None
    if pd is not None and isinstance(w_new, pd.Series):
        if w_old is None:
            old = pd.Series(dtype=float)
        elif isinstance(w_old, pd.Series):
            old = w_old.astype(float)
        else:  # a plain list or array lines up by position with w_new
            arr = np.asarray(w_old, dtype=float)
            if arr.shape != (len(w_new),):
                raise ValueError("w_old without labels must have the same length as w_new")
            old = pd.Series(arr, index=w_new.index)
        new, old = w_new.astype(float).align(old, join="outer", fill_value=0.0)
        diff = (new - old).to_numpy()
    else:
        new = np.asarray(w_new, dtype=float)
        diff = new - (np.zeros_like(new) if w_old is None else np.asarray(w_old, dtype=float))
    if np.isnan(diff).any():
        raise ValueError("weights contain NaN")
    total = float(np.abs(diff).sum())
    return 0.5 * total if halve else total


def ema(x, span=None, alpha=None, seed="first"):
    """Exponential moving average y_t = alpha * x_t + (1 - alpha) * y_{t-1}, with alpha given directly or as
    2 / (span + 1) (pass exactly one). Returns a float array the length of x. seed="first" starts at y_0 = x_0 (pandas
    x.ewm(span=..., adjust=False).mean()); seed="sma" needs span and starts at y_{span-1} = mean(x_0..x_{span-1}), with
    NaN before it."""
    a = np.asarray(x, dtype=float)
    if a.ndim != 1 or len(a) == 0:
        raise ValueError("x must be a non-empty one-dimensional array")
    if np.isnan(a).any():
        raise ValueError("x contains NaN: clean the data first")
    if (span is None) == (alpha is None):
        raise ValueError("pass exactly one of span (alpha = 2 / (span + 1)) or alpha")
    if span is not None:
        if span < 1:
            raise ValueError("span must be >= 1")
        alpha = 2.0 / (span + 1.0)
    if not 0 < alpha <= 1:
        raise ValueError("alpha must be in (0, 1]")
    out = np.full(len(a), np.nan)
    if seed == "first":
        start = 0
        out[0] = a[0]
    elif seed == "sma":
        if span is None or int(span) != span:
            raise ValueError("seed='sma' needs an integer span (the length of the starting simple average)")
        start = int(span) - 1
        if start >= len(a):
            raise ValueError(f"seed='sma' needs at least span = {int(span)} values, got {len(a)}")
        out[start] = a[: start + 1].mean()
    else:
        raise ValueError("seed must be 'first' (y_0 = x_0) or 'sma' (y_{span-1} = mean of the first span values)")
    for t in range(start + 1, len(a)):
        out[t] = alpha * a[t] + (1 - alpha) * out[t - 1]
    return out


class CashLedger:
    """A self-financing book: cash plus positions per asset (None for a single asset). See cash_ledger."""

    def __init__(self, cash=0.0, rate=0.0, dt=0.0):
        self.cash = float(cash)
        self.rate = float(rate)
        self.dt = float(dt)
        self.positions: dict = {}
        self.fees = 0.0

    def trade(self, qty, price, fee=0.0, asset=None):
        """Buy qty (sell when qty < 0) at price: cash -= qty * price + fee; fee is a non-negative cost. Returns the
        cash after the trade."""
        if fee < 0:
            raise ValueError("fee must be >= 0 (a cost, paid on buys and sells alike)")
        qty, price = float(qty), float(price)
        if np.isnan(qty) or np.isnan(price):
            raise ValueError("qty or price is NaN")
        self.cash -= qty * price + float(fee)
        self.fees += float(fee)
        self.positions[asset] = self.positions.get(asset, 0.0) + qty
        return self.cash

    def accrue(self, dt=None):
        """Grow (or, when negative, charge) the cash at the risk-free rate: cash *= exp(rate * dt), dt defaulting to
        the ledger's dt. Returns the cash after accrual."""
        self.cash *= float(np.exp(self.rate * (self.dt if dt is None else float(dt))))
        return self.cash

    def value(self, prices):
        """Mark to market: cash + sum of position * price, prices a number (single asset) or a dict asset -> price.
        Returns a float."""
        if not isinstance(prices, dict):
            other = [a for a, q in self.positions.items() if a is not None and q != 0]
            if other:
                raise ValueError(f"positions in {other}: pass a dict of prices per asset")
            prices = {None: prices}
        total = self.cash
        for asset, qty in self.positions.items():
            if qty == 0:
                continue
            if asset not in prices:
                raise KeyError(f"no price for asset {asset!r}")
            total += qty * float(prices[asset])
        return float(total)


def cash_ledger(cash=0.0, rate=0.0, dt=0.0):
    """A self-financing cash book in which every trade moves cash by its notional plus its fee (trade(qty, price,
    fee=0.0, asset=None) does cash -= qty * price + fee, a sale being qty < 0; accrue() does cash *= exp(rate * dt);
    value(price or {asset: price}) is cash plus positions marked to market). Returns a CashLedger with those methods
    and the attributes cash, positions and fees; replicate a hedge by trading the change in delta each step."""
    return CashLedger(cash, rate, dt)
