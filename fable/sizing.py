"""Sizing by simulation: how deep can the falls get at a given size?

Stationary block bootstrap of a strategy's daily returns (blocks of random length, mean `block` days,
so streaks and volatility clusters survive), optionally with the average return cut (`haircut`: 0.5 =
live edge is half the backtest's; 1.0 = no edge left). For each size it reports, over `years`:
the chance of ever being `stop` below a peak (the paper desk closes a book for good at -35%), the
median and the bad-case (5th percentile) yearly return and the median worst fall.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _paths(r: np.ndarray, n_days: int, n_paths: int, block: int, rng) -> np.ndarray:
    n = len(r)
    out = np.empty((n_paths, n_days))
    for i in range(n_paths):
        idx = np.empty(n_days, dtype=np.int64)
        k = 0
        while k < n_days:
            start = rng.integers(n)
            length = min(rng.geometric(1.0 / block), n_days - k)
            idx[k:k + length] = (start + np.arange(length)) % n
            k += length
        out[i] = r[idx]
    return out


def size_table(daily_ret: pd.Series, scales=(1.0, 1.25, 1.5, 2.0), haircuts=(0.0, 0.5, 1.0), years: float = 2.0,
               stop: float = 0.35, block: int = 20, n_paths: int = 4000, seed: int = 7) -> pd.DataFrame:
    r = daily_ret.dropna().to_numpy()
    rng = np.random.default_rng(seed)
    n_days = int(round(365 * years))
    base = _paths(r, n_days, n_paths, block, rng)
    mu = r.mean()
    rows = []
    for h in haircuts:
        x = base - h * mu                           # remove a share of the average daily return
        for s in scales:
            nav = np.cumprod(1.0 + s * x, axis=1)
            peak = np.maximum.accumulate(np.maximum(nav, 1.0), axis=1)
            dd = (nav / peak - 1.0).min(axis=1)
            ann = nav[:, -1] ** (1.0 / years) - 1.0
            rows.append({"edge kept": f"{1 - h:.0%}", "size": s, f"P(fall >= {stop:.0%} in {years:g}y)": float((dd <= -stop).mean()),
                         "median yearly return": float(np.median(ann)), "bad case (5%) yearly": float(np.quantile(ann, 0.05)),
                         "P(losing over the period)": float((nav[:, -1] < 1).mean()), "median worst fall": float(np.median(dd)),
                         "bad case (5%) worst fall": float(np.quantile(dd, 0.05))})
    return pd.DataFrame(rows)
