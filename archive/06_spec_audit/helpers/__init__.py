"""General finance helpers for the agent's code (tested; every convention is an explicit argument).

Two levels, like the skills: cards() is one line per group (what it covers and when to use it), shown to the model
up front; index(group) is the group's function list (signature and first docstring sentence, built from the code
itself so it cannot drift) plus one usage line, which the model loads when it needs the group. Every usage line is
run by the tests.
"""
from __future__ import annotations

import importlib
import inspect

GROUPS = {
    "options": ("Option prices and Greeks in closed form (Black-Scholes, Black-76, digitals, single and binary barriers, "
                "one-touch, lookbacks, compound, chooser, exchange and spread, Barone-Adesi-Whaley, CRR tree), Crank-Nicolson "
                "finite-difference grid with PSOR (American, cash dividends) and its exercise boundary, implied "
                "volatility, discrete-monitoring barrier shift, put-call parity forward, out-of-the-money side",
                "pricing options or checking a numerical pricer"),
    "realized_vol": ("Realized volatility estimators: close-to-close, Parkinson, Garman-Klass, Rogers-Satchell, Yang-Zhang, "
                     "realized and bipower variation, microstructure noise",
                     "volatility from prices, OHLC or intraday bars"),
    "risk": ("VaR and ES (historical on losses or returns, discrete distributions, normal, Student-t, GPD tail), ES "
             "contributions, EWMA variance and covariance, Euler volatility contributions, age-weighted historical VaR, Hill "
             "and GPD tail fits, Kupiec and Christoffersen backtests, Vasicek default rates",
             "risk measures, tail risk and VaR backtests"),
    "performance": ("Wealth and drawdown paths, annualized return and volatility, Sharpe, Sortino, turnover, EMA, "
                    "self-financing cash ledger (trades, fees, interest accrual)",
                    "backtest or portfolio performance statistics and delta-hedge or strategy cash accounting"),
    "data": ("Read any data file by extension, counted cleaning steps (dedupe, collapse, drop rows, outlier mask), "
             "winsorize, audit, money strings, largest-remainder rounding, trading-session filter, OHLCV resampling, "
             "date-range filter (whole-day end), earliest-date argmax/argmin, session time grid, word tokens and "
             "lexicon sentiment score, parse dates once (reports NaT), save one result at a time into a JSON file",
             "loading and cleaning inputs"),
    "fixed_income": ("Day counts, compounding, bond cash flows, yield, duration and convexity, par bootstrap (full grid or "
                     "maturities with gaps), "
                     "Nelson-Siegel-Svensson, key-rate bumps, curve interpolation, business-day and month arithmetic, "
                     "Hull-White short-rate model (bond prices, bond options, caplets and floorlets, Jamshidian "
                     "swaptions, trinomial tree fitted to the curve, European and Bermudan swaptions on the tree)",
                     "bonds, curves, interest rates and short-rate models"),
    "fx": ("Covered-interest-parity forwards and implied rates, FX option deltas (spot, forward, premium-adjusted) and strikes from delta",
           "FX forwards and FX options"),
    "regression": ("OLS with classical, White or Newey-West errors, OLS with named alpha and betas, Newey-West mean, "
                   "Fama-MacBeth, GRS test, PCA, cross-sectional z-scores, quantile buckets, rank IC and walk-forward (rolling out-of-sample) splits",
                   "factor regressions, market-model betas and alphas, event-study abnormal returns, lead-lag and "
                   "predictive regressions, t-statistics"),
    "garch": ("GARCH(1,1) variance, likelihood, fit (including the arch package's backcast start) and forecast",
              "conditional volatility models"),
    "processes": ("Ornstein-Uhlenbeck fit, moments (with jumps) and exact paths, GBM paths from your own draws, "
                  "correlated normal draws, Brownian first-passage probabilities",
                  "mean reversion, path simulation and hitting times"),
    "copula": ("Pseudo-observations, Kendall's tau to parameter, densities, samplers and tail dependence (Gaussian, t, "
               "Clayton, Gumbel, Frank)",
               "dependence modelling"),
    "sec": ("Parsers for Form 13F data sets, Form 4 XML and inline XBRL 10-K/10-Q facts",
            "inputs that are SEC filings"),
}
MODULES = tuple(GROUPS)

# One call per group showing argument order and convention strings. The tests run each line with numpy as np and
# pandas as pd in scope.
USAGE = {
    "options": 'bs_greeks(100.0, 95.0, 0.5, 0.03, 0.2, "call", q=0.01, vega_unit="per_percent", '
               'theta_unit="per_calendar_day", days_per_year=365); '
               'res = fd_crank_nicolson(100.0, 100.0, 1.0, 0.05, 0.3, "put", True, 200, 200, 300.0, '
               'dividends=[(0.25, 2.5)]); exercise_boundary(res)',
    "realized_vol": "annualize(close_to_close([100.0, 101.0, 99.5, 102.0, 101.2], ddof=1, log_returns=True), 252)",
    "risk": 'historical_var([0.02, -0.01, 0.05, 0.03, 0.01], 0.8, "inverted_cdf", "losses"); '
            'historical_es([0.02, -0.01, 0.05, 0.03, 0.01], 0.8, "losses", "above_var", method="inverted_cdf")',
    "performance": 'sharpe_ratio([0.01, -0.02, 0.015, 0.005], 252, 1, "arithmetic", 0.0); '
                   'max_drawdown([0.01, -0.02, 0.015], "simple", True, "positive")',
    "data": 'parse_amount(["$1.2 M", "(350)"], {"M": 1e6}); '
            'dedupe(pd.DataFrame({"date": [1, 1, 2], "x": [5, 6, 7]}), ["date"], keep="last")',
    "fixed_income": 't, cf, accrued = bond_cashflows(100, 0.05, 5.0, 2); bond_risk(t, cf, 0.045, 2); '
                    'year_fraction("2024-01-31", "2024-07-31", "ACT/360"); c = log_linear_curve([1, 2, 5], [0.97, 0.94, '
                    '0.86]); hw_caplet(c, 0.1, 0.01, 1.0, 1.5, 0.03); tr = hw_tree(c, 0.1, 0.01, 0.25, 8); '
                    'hw_tree_swaption(tr, [1.0, 1.5], [1.5, 2.0], [0.015, 1.015])',
    "fx": 'fx_forward(1.10, 0.05, 0.03, 182 / 360, 182 / 365, "simple"); '
          'fx_strike_from_delta(0.25, 1.10, 0.5, 0.05, 0.03, 0.10, "call", "spot")',
    "regression": 'ols([1.0, 2.1, 2.9, 4.2, 5.1, 5.8], [1, 2, 3, 4, 5, 6], True, "newey_west", lags=1, '
                  'small_sample=False)["se"]',
    "garch": 'fit = garch11_fit(np.random.default_rng(0).standard_normal(500) * 0.01, "zero", "sample_ddof1"); '
             'garch11_forecast(fit["sigma2"][-1], fit["omega"], fit["alpha"], fit["beta"], 10)',
    "processes": 'x = ou_paths_exact(0.05, 5.0, 0.03, 0.02, 1 / 252, np.random.default_rng(0).standard_normal(500)); '
                 'ou_fit(x, 1 / 252, "exact", 2)',
    "copula": 'rho = kendall_tau_to_param(0.4, "t"); copula_sample(1000, "t", rho, np.random.default_rng(0), df=5)',
    "sec": 'amendment_kind("Y", "RESTATEMENT"); parse_sec_date(["31-DEC-2025"])',
}


def cards() -> str:
    """Level 1: one line per group, what it covers and when to use it."""
    return "\n".join(f"- {name}: {what}. Use for {when}." for name, (what, when) in GROUPS.items())


def _lines(name: str) -> list[str]:
    module = importlib.import_module(f"{__name__}.{name}")
    out = []
    for fname, fn in inspect.getmembers(module, inspect.isfunction):
        if fname.startswith("_") or fn.__module__ != module.__name__:
            continue
        doc = (inspect.getdoc(fn) or "").split("\n\n")[0].replace("\n", " ")
        first = doc.split(". ")[0].rstrip(".")
        # 4_9: what it returns, when the docstring says (models guessed return shapes and lost requests unpacking)
        returns = next((s.strip().rstrip(".") for s in doc.split(". ")[1:] if s.strip().startswith("Returns")), "")
        out.append(f"  {fname}{inspect.signature(fn)}: {first}" + (f". {returns}" if returns else ""))
    return out


def index(group: str | None = None) -> str:
    """Level 2 of one group (its functions and a usage line), or of every group when group is None."""
    names = MODULES if group is None else (group,)
    unknown = [n for n in names if n not in GROUPS]
    if unknown:
        raise ValueError(f"no helper group {unknown[0]!r}; groups: {', '.join(MODULES)}")
    lines = []
    for name in names:
        lines.append(f"helpers.{name}:  (from helpers.{name} import ...)")
        lines += _lines(name)
        lines.append(f"  e.g. {USAGE[name]}")
    return "\n".join(lines)
