"""Discovery tools (not money-accurate): rank ICs and quantile spreads of features vs forward returns.

Timing: a feature value at row t is known at the close of bar t; the forward return over h bars is
close[t+h] / close[t] - 1 (enter at the close of t). Anything promising found here must then be
re-tested in the account engine with costs and funding.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def fwd_ret(close: pd.DataFrame, h: int) -> pd.DataFrame:
    return close.shift(-h) / close - 1.0


def _rank_rows(a: np.ndarray) -> np.ndarray:
    """Row-wise ranks scaled to [-0.5, 0.5]; NaN stays NaN."""
    r = pd.DataFrame(a).rank(axis=1).to_numpy()
    n = np.isfinite(a).sum(axis=1, keepdims=True).astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (r - 0.5) / n - 0.5


def row_corr(a: np.ndarray, b: np.ndarray, min_n: int = 8):
    m = np.isfinite(a) & np.isfinite(b)
    n = m.sum(axis=1).astype(float)
    a0 = np.where(m, a, 0.0)
    b0 = np.where(m, b, 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        ma, mb = a0.sum(1) / n, b0.sum(1) / n
        cov = (a0 * b0).sum(1) / n - ma * mb
        va = (a0 * a0).sum(1) / n - ma * ma
        vb = (b0 * b0).sum(1) / n - mb * mb
        c = cov / np.sqrt(va * vb)
    c[n < min_n] = np.nan
    return c, n


def rank_ic(feature: pd.DataFrame, fwd: pd.DataFrame, mask: pd.DataFrame) -> pd.Series:
    """Per-row Spearman correlation between feature and forward return over the cells in mask."""
    a = feature.to_numpy(dtype=float).copy()
    b = fwd.to_numpy(dtype=float).copy()
    ok = mask.to_numpy(dtype=bool) & np.isfinite(a) & np.isfinite(b)
    a[~ok] = np.nan
    b[~ok] = np.nan
    c, _ = row_corr(_rank_rows(a), _rank_rows(b))
    return pd.Series(c, index=feature.index)


def ic_summary(ic: pd.Series, h: int) -> dict:
    x = ic.dropna()
    if len(x) < 30:
        return {"ic": np.nan, "t": np.nan, "n": len(x)}
    # forward windows overlap h bars: shrink the sample size by h
    t = x.mean() / x.std() * np.sqrt(len(x) / max(h, 1))
    out = {"ic": float(x.mean()), "t": float(t), "n": int(len(x))}
    for y, g in x.groupby(x.index.year):
        out[f"ic{y % 100:02d}"] = float(g.mean())
    return out


def ic_table(features: dict[str, pd.DataFrame], close: pd.DataFrame, mask: pd.DataFrame,
             horizons=(1, 3, 7, 14), start=None, end=None) -> pd.DataFrame:
    rows = []
    for h in horizons:
        fw = fwd_ret(close, h)
        for name, f in features.items():
            ic = rank_ic(f, fw, mask).loc[start:end]
            rows.append({"feature": name, "h": h, **ic_summary(ic, h)})
    return pd.DataFrame(rows)


def quantile_weights(feature: pd.DataFrame, mask: pd.DataFrame, q: float = 0.2, min_n: int = 10) -> pd.DataFrame:
    """Dollar-neutral weights: +1/n_top on the top q by feature, -1/n_bot on the bottom q (gross 2)."""
    a = feature.to_numpy(dtype=float).copy()
    a[~(mask.to_numpy(dtype=bool) & np.isfinite(a))] = np.nan
    r = _rank_rows(a) + 0.5                      # (0, 1)
    n = np.isfinite(a).sum(axis=1, keepdims=True)
    top = (r > 1 - q) & (n >= min_n)
    bot = (r <= q) & (n >= min_n)
    with np.errstate(invalid="ignore", divide="ignore"):
        w = top / np.maximum(top.sum(1, keepdims=True), 1) - bot / np.maximum(bot.sum(1, keepdims=True), 1)
    return pd.DataFrame(w, index=feature.index, columns=feature.columns)


def spread_stats(w: pd.DataFrame, close: pd.DataFrame, fee: float = 0.001, hold: int = 1, per_year: float = 365.0,
                 fund: pd.DataFrame | None = None, start=None, end=None) -> dict:
    """Quick P&L of a weight matrix re-set every `hold` bars (held in between), per unit of gross 2:
    gross return, cost from turnover, funding. Rough (simple returns, no compounding of drift)."""
    if hold > 1:
        keep = np.arange(len(w)) % hold == 0
        w = w.where(pd.Series(keep, index=w.index), np.nan, axis=0).ffill().fillna(0.0)
    r1 = close.pct_change().shift(-1)            # return of the bar after the decision
    g = (w * r1).sum(axis=1)
    turn = w.diff().abs().sum(axis=1)
    cost = turn * fee
    f = (w * fund.shift(-1)).sum(axis=1) if fund is not None else 0.0
    net = (g - cost - f).loc[start:end].dropna()
    g = g.loc[start:end]
    ann = np.sqrt(per_year)
    out = {"gross_ann": float(g.mean() * per_year), "net_ann": float(net.mean() * per_year),
           "sharpe_net": float(net.mean() / net.std() * ann) if net.std() > 0 else np.nan,
           "turn_per_bar": float(turn.loc[start:end].mean())}
    eq = (1 + net).cumprod()
    out["max_dd"] = float((eq / eq.cummax() - 1).min())
    for y, x in net.groupby(net.index.year):
        out[f"net{y % 100:02d}"] = float(x.sum())
    return out


def zscore_ts(x: pd.DataFrame, win: int, min_periods: int | None = None) -> pd.DataFrame:
    mp = min_periods or max(10, win // 2)
    m = x.rolling(win, min_periods=mp).mean()
    s = x.rolling(win, min_periods=mp).std()
    return (x - m) / s.replace(0, np.nan)
