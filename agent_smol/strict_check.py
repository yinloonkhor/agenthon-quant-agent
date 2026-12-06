"""Dev-only strict check for the exemplar unit (t1-EXAMPLE-bs-greeks-pde): compares a results.parquet with closed-form
Black-Scholes values. The unit's own checker is weak (it never checks theta and only bounds the other Greeks), so a
reward of 1.0 can hide a wrong sign or formula. Use this to judge harness versions; it is not part of the image.

Run where numpy, pandas, scipy and pyarrow exist (the sandbox image):
  docker run --rm -v <repo>:/repo:ro -v <output_dir>:/out:ro --entrypoint python t1-agent:dev \
      /repo/agent_smol/strict_check.py /repo/units/t1-EXAMPLE-bs-greeks-pde /out

Conventions of the exemplar: no dividends, vega per 1.0 of volatility, theta per calendar day (dV/dt / 365).
Verdict per column: EXACT (max error <= 1e-6 of the column's scale), NUMERIC (<= 2e-2 of the scale, fine for a PDE
solution), SIGN FLIP (the negated output would be exact or numeric), WRONG. Exit status 0 only if every column is
EXACT or NUMERIC.
"""
from __future__ import annotations

import pathlib
import sys

import numpy as np
import pandas as pd
from scipy.stats import norm


def reference(df: pd.DataFrame) -> pd.DataFrame:
    s, k, t, r, sig = (df[c].to_numpy(float) for c in ("S", "K", "T", "r", "sigma"))
    call = (df["option_type"] == "call").to_numpy()
    sq = np.sqrt(t)
    d1 = (np.log(s / k) + (r + 0.5 * sig**2) * t) / (sig * sq)
    d2 = d1 - sig * sq
    disc = k * np.exp(-r * t)
    price = np.where(call, s * norm.cdf(d1) - disc * norm.cdf(d2), disc * norm.cdf(-d2) - s * norm.cdf(-d1))
    delta = np.where(call, norm.cdf(d1), norm.cdf(d1) - 1.0)
    gamma = norm.pdf(d1) / (s * sig * sq)
    vega = s * norm.pdf(d1) * sq
    theta_year = -s * norm.pdf(d1) * sig / (2 * sq) + np.where(call, -r * disc * norm.cdf(d2), r * disc * norm.cdf(-d2))
    return pd.DataFrame({"option_id": df["option_id"].to_numpy(), "price": price, "delta": delta, "gamma": gamma,
                         "vega": vega, "theta": theta_year / 365.0})


def verdict(got: np.ndarray, ref: np.ndarray) -> tuple[str, float, float]:
    scale = max(float(np.max(np.abs(ref))), 1e-12)
    err = float(np.max(np.abs(got - ref))) / scale
    flipped = float(np.max(np.abs(-got - ref))) / scale
    if err <= 1e-6:
        return "EXACT", err, scale
    if err <= 2e-2:
        return "NUMERIC", err, scale
    if flipped <= 2e-2:
        return "SIGN FLIP", err, scale
    return "WRONG", err, scale


def main(unit_dir: str, out_dir: str) -> int:
    inputs = pd.read_parquet(pathlib.Path(unit_dir) / "environment" / "data" / "options.parquet")
    got = pd.read_parquet(pathlib.Path(out_dir) / "results.parquet")
    ref = reference(inputs)
    if list(got["option_id"]) != list(ref["option_id"]):
        got = got.set_index("option_id").loc[ref["option_id"]].reset_index()
    bad = 0
    for col in ("price", "delta", "gamma", "vega", "theta"):
        name, err, scale = verdict(got[col].to_numpy(float), ref[col].to_numpy(float))
        bad += name not in ("EXACT", "NUMERIC")
        print(f"{col:6} {name:10} max error {err:.2e} of scale {scale:.3g}")
    print("STRICT PASS" if not bad else f"STRICT FAIL ({bad} column(s))")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1], sys.argv[2]))
