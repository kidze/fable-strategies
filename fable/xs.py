"""Cross-sectional long-short books: construction and a luck-resistant scorecard.

Construction (all inputs known at the close of the row they sit on):
  universe  -> the `top` most traded coins (30-day median, point in time), listed >= `min_age` bars
  xrank     -> a feature ranked across the universe, centred to [-0.5, 0.5]
  slots     -> each row: long the K best, short the K worst by score, every name the same size
  tranche   -> the traded book = average of the last `hold` rows' slot books (overlapping tranches,
               so no result depends on which weekday the book is re-set)
Scorecard: account engine (fees + funding) plus where the money came from: by coin, by leg,
without the few best coins, with funding capped.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .engine import backtest
from .research import _rank_rows


def universe(p, top: int = 100, min_age: int = 30) -> pd.DataFrame:
    age = p.valid.cumsum()
    return (p.liq_rank <= top) & (age >= min_age) & p.valid


def xrank(f: pd.DataFrame, u: pd.DataFrame) -> pd.DataFrame:
    a = f.to_numpy(dtype=float).copy()
    a[~(u.to_numpy(dtype=bool) & np.isfinite(a))] = np.nan
    return pd.DataFrame(_rank_rows(a), index=f.index, columns=f.columns)


def combo(ranks: list[pd.DataFrame], wts=None, need_all: bool = True) -> pd.DataFrame:
    """Weighted mean of centred ranks. need_all: a coin missing any input gets no score."""
    wts = [1.0] * len(ranks) if wts is None else list(wts)
    num = sum(w * r.fillna(0.0) for w, r in zip(wts, ranks))
    den = sum(w * r.notna() for w, r in zip(wts, ranks))
    out = num / den.replace(0, np.nan)
    if need_all:
        ok = ranks[0].notna()
        for r in ranks[1:]:
            ok &= r.notna()
        out = out.where(ok)
    return out


def slots(score: pd.DataFrame, k: int = 20, frac: float | None = None, long: float = 0.5, short: float = 0.5,
          min_n: int = 30, vol: pd.DataFrame | None = None) -> pd.DataFrame:
    """Each row: +long/K on the K best scores, -short/K on the K worst. K fixed (or frac of the names
    with a score). Rows with fewer than min_n scored names are flat. vol: weights ~ 1/vol inside a leg."""
    a = score.to_numpy(dtype=float)
    n = np.isfinite(a).sum(axis=1)
    order = np.argsort(np.where(np.isfinite(a), a, np.inf), axis=1, kind="stable")       # ascending, NaN last
    w = np.zeros_like(a)
    iv = None
    if vol is not None:
        iv = 1.0 / np.clip(vol.to_numpy(dtype=float), 1e-4, None)
        iv = np.where(np.isfinite(iv), iv, 0.0)
    for i in range(len(a)):
        if n[i] < min_n:
            continue
        kk = k if frac is None else max(1, int(round(frac * n[i])))
        kk = min(kk, n[i] // 2)
        lo = order[i, :kk]
        hi = order[i, n[i] - kk:n[i]]
        if iv is None:
            w[i, hi] = long / kk
            w[i, lo] = -short / kk
        else:
            sh, sl = iv[i, hi].sum(), iv[i, lo].sum()
            if sh > 0:
                w[i, hi] = long * iv[i, hi] / sh
            if sl > 0:
                w[i, lo] = -short * iv[i, lo] / sl
    return pd.DataFrame(w, index=score.index, columns=score.columns)


def tranche(P: pd.DataFrame, hold: int = 7) -> pd.DataFrame:
    """Average of the last `hold` rows (explicit sum, rounded, so equal targets compare equal)."""
    acc = P.copy()
    for i in range(1, hold):
        acc = acc + P.shift(i).fillna(0.0)
    return (acc / hold).round(10)


def every(P: pd.DataFrame, hold: int = 7, off: int = 0) -> pd.DataFrame:
    """Take the book every `hold` rows and hold it in between (single tranche)."""
    keep = (np.arange(len(P)) % hold) == off
    return P.where(pd.Series(keep, index=P.index), np.nan, axis=0).ffill().fillna(0.0)


def attribution(res) -> dict:
    """Where the account's return came from. Unit: NAV fractions (sum of per-bar P&L / NAV at bar start),
    so one coin's lucky week late in the test is not inflated by compounding."""
    pos, px = res.positions, res.close
    prev = px.shift(1)
    prev.iloc[0] = res.open_px
    price = (pos * (px - prev)).fillna(0.0)
    fund = -res.funding_paid
    nav0 = res.nav.iloc[:-1].to_numpy()
    pc = price.div(nav0, axis=0)
    fc = fund.div(nav0, axis=0)
    tot = pc + fc
    by = tot.sum().sort_values()
    traded = by[(pos != 0).any()]
    lng = tot.where(pos > 0, 0.0).sum(axis=1)
    sht = tot.where(pos < 0, 0.0).sum(axis=1)
    fees = res.fills.groupby("bar")["fee"].sum() if len(res.fills) else pd.Series(dtype=float)
    k0 = res.counters["k0"]
    fee_r = np.zeros(len(nav0))
    if len(fees):
        ii = fees.index.to_numpy() - k0 + 1          # fee at close of bar b is paid from the NAV of bar b+1's start
        ok = (ii >= 0) & (ii < len(nav0))
        fee_r[ii[ok]] = fees.to_numpy()[ok] / nav0[ii[ok]]
    daily = tot.sum(axis=1)
    return {"by_coin": by, "daily": daily, "price": float(pc.sum().sum()), "funding": float(fc.sum().sum()),
            "fees": float(fee_r.sum()), "long": float(lng.sum()), "short": float(sht.sum()),
            "n_coins": int(len(traded)), "pct_coins_up": float((traded > 0).mean()) if len(traded) else np.nan,
            "top1": float(by.iloc[-1]) if len(by) else 0.0, "top5": float(by.tail(5).sum()),
            "bot5": float(by.head(5).sum()), "top_names": list(by.tail(5).index[::-1]),
            "bot_names": list(by.head(5).index), "tot": tot}


def trimmed_cagr(res, att: dict, drop: int = 5) -> float:
    """CAGR if the `drop` best coins had made nothing (their P&L removed bar by bar)."""
    names = list(att["by_coin"].tail(drop).index)
    r = res.nav.pct_change().iloc[1:].fillna(0.0).to_numpy()          # a dead account returns 0 afterwards
    r2 = r - att["tot"][names].sum(axis=1).to_numpy()
    years = (res.nav.index[-1] - res.nav.index[0]) / pd.Timedelta(days=365.25)
    return float(np.prod(1 + r2) ** (1 / years) - 1)


def score_book(w: pd.DataFrame, p, start="2021-01-01", end=None, label: str = "", drop: int = 5,
               rebalance: str | None = "1D", **kw) -> dict:
    """rebalance='1D': every position is re-sized to its target share of the account once a day. Without a
    re-size a losing short keeps its contracts while the account shrinks, and leverage runs away."""
    res = backtest(w, p, start=start, end=end, rebalance=rebalance, **kw)
    m = res.metrics()
    a = attribution(res)
    row = {"case": label, "cagr": m["cagr"], "max_dd": m["max_dd"], "calmar": m["calmar"], "sharpe": m["sharpe"],
           "turn": m["turnover_per_year"], "cagr_x5": trimmed_cagr(res, a, drop), "top1": a["top1"], "top5": a["top5"],
           "bot5": a["bot5"], "up%": a["pct_coins_up"], "price": a["price"], "fund": a["funding"],
           "long": a["long"], "short": a["short"], "worst_d": float(res.nav.pct_change().min()),
           "best_d": float(res.nav.pct_change().max())}
    row.update({f"y{k[2:]}": v for k, v in m["per_year"].items()})
    row["_res"], row["_att"] = res, a
    return row


def table(rows: list[dict]) -> pd.DataFrame:
    return pd.DataFrame([{k: v for k, v in r.items() if not k.startswith("_")} for r in rows])


def daily_to_bars(Wd: pd.DataFrame, index: pd.DatetimeIndex, bar="1h") -> pd.DataFrame:
    """Daily weights (row d = decided at the close of UTC day d) placed on a finer grid: the row of the
    last bar of day d carries W[d]; it is held until the last bar of the next day."""
    bar = pd.Timedelta(bar)
    w = Wd.copy()
    w.index = w.index + pd.Timedelta("1D") - bar
    return w.reindex(index, method="ffill").fillna(0.0)


def frozen_pnl(res, valid: pd.DataFrame, bars: int = 24 * 7) -> dict:
    """Positions stuck in a coin that has not traded for `bars` bars (delisted): how big they are and
    whether they ever changed the account's value afterwards (they must not: a dead coin is carried at
    its last traded price; a symbol that is relisted later would show up here as a jump)."""
    v = valid.reindex(res.positions.index).to_numpy(dtype=bool)
    stale = np.zeros(v.shape, dtype=np.int32)
    run = np.zeros(v.shape[1], dtype=np.int32)
    for i in range(len(v)):
        run = np.where(v[i], 0, run + 1)
        stale[i] = run
    pos = res.positions.to_numpy()
    px = res.close.to_numpy()
    nav0 = res.nav.iloc[:-1].to_numpy()
    frozen = (pos != 0) & (stale >= bars)
    prev = np.vstack([res.open_px.to_numpy()[None, :], px[:-1]])
    pnl = np.where(frozen, pos * (px - prev), 0.0) / nav0[:, None]
    gross = np.where(frozen, np.abs(pos * px), 0.0).sum(axis=1) / nav0
    coins = [res.positions.columns[j] for j in np.flatnonzero(frozen.any(axis=0))]
    return {"coins": coins, "max_gross_share": float(gross.max()) if len(gross) else 0.0,
            "end_gross_share": float(gross[-1]) if len(gross) else 0.0,
            "pnl_net": float(np.nansum(pnl)), "pnl_abs": float(np.nansum(np.abs(pnl)))}
