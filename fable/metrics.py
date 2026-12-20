"""Metrics of one simulated account. Every figure comes from the marked NAV path (one mark per bar close of
the panel the account ran on) or the fills. Ported from kidze-opus r2 (opus/metrics.py); bar size generalised."""
from __future__ import annotations

import numpy as np
import pandas as pd

YEAR = pd.Timedelta(days=365.25)


def _episodes(r) -> pd.DataFrame:
    """Position episodes per coin: from opening (from flat or a flip) to flat/flip. Resizes inside the
    same direction stay in one episode. P&L = price moves on the held contracts - funding - fees
    (a flip's fee is split by contracts closed vs opened). Open episodes are marked at the end."""
    frames = []
    k0 = r.counters["k0"]
    nw = len(r.positions)
    for coin in r.positions.columns:
        P = r.positions[coin].to_numpy()
        if not np.any(P != 0.0):
            continue
        close = r.close[coin].to_numpy()
        prev = np.concatenate(([r.open_px[coin]], close[:-1]))
        pnl_bar = np.where(P != 0.0, P * (close - prev), 0.0)  # 0 * NaN before listing would poison sums
        fund = r.funding_paid[coin].to_numpy()
        s = np.sign(P)
        s_prev = np.concatenate(([0.0], s[:-1]))
        s_next = np.concatenate((s[1:], [0.0]))
        start_mask = (s != 0.0) & (s != s_prev)
        starts = np.flatnonzero(start_mask)
        ends = np.flatnonzero((s != 0.0) & (s != s_next))
        ep = np.cumsum(start_mask) * (s != 0.0)
        n_ep = len(starts)
        fee_ep = np.zeros(n_ep + 1)
        f = r.fills[r.fills["coin"] == coin]
        ra = f["bar"].to_numpy() - k0 + 1  # row whose holding each fill sets
        fee = f["fee"].to_numpy()
        new_ep = ep[ra]
        old_ep = np.where(ra >= 1, ep[np.maximum(ra - 1, 0)], 0)
        flip = (new_ep > 0) & (old_ep > 0) & (new_ep != old_ep)
        q_new = np.abs(P[ra])
        q_old = np.abs(P[np.maximum(ra - 1, 0)])
        share_new = np.where(flip, q_new / np.where(flip, q_new + q_old, 1.0), 1.0)
        tgt_new = np.where(new_ep > 0, new_ep, old_ep)
        np.add.at(fee_ep, tgt_new, fee * np.where(new_ep > 0, share_new, 1.0))
        np.add.at(fee_ep, np.where(flip, old_ep, 0), np.where(flip, fee * (1.0 - share_new), 0.0))
        cp = np.concatenate(([0.0], np.cumsum(pnl_bar)))
        cf = np.concatenate(([0.0], np.cumsum(fund)))
        pnl_px = cp[ends + 1] - cp[starts]
        fnd = cf[ends + 1] - cf[starts]
        fees = fee_ep[1:]
        pnl = pnl_px - fnd - fees
        notional = np.abs(P[starts]) * prev[starts]
        frames.append(pd.DataFrame({
            "coin": coin, "side": np.where(s[starts] > 0, "long", "short"),
            "entry_time": r.positions.index[starts], "exit_time": r.positions.index[ends] + r.bar,
            "bars": ends - starts + 1, "pnl": pnl, "ret": np.where(notional > 0, pnl / np.where(notional > 0, notional, 1.0), np.nan),
            "fees": fees, "funding": fnd, "open_at_end": (ends == nw - 1) & (s[ends] != 0.0),
        }))
    if not frames:
        return pd.DataFrame(columns=["coin", "side", "entry_time", "exit_time", "bars", "pnl", "ret", "fees", "funding", "open_at_end"])
    return pd.concat(frames, ignore_index=True)


def _period_returns(nav: pd.Series, freq: str) -> pd.Series:
    t0, t1 = nav.index[0], nav.index[-1]
    edges = pd.date_range(t0.floor("D"), t1, freq=freq)
    edges = [t0] + [e for e in edges if t0 < e < t1] + [t1]
    vals = [nav.asof(e) for e in edges]
    labels = [e for e in edges[:-1]]
    out = pd.Series([vals[i + 1] / vals[i] - 1 if vals[i] > 0 else np.nan for i in range(len(vals) - 1)],
                    index=pd.DatetimeIndex(labels))
    return out


def nav_metrics(nav: pd.Series) -> dict:
    """Metrics that need only the marked NAV path (also used for multi-sleeve portfolios)."""
    v0, v1 = float(nav.iloc[0]), float(nav.iloc[-1])
    t0, t1 = nav.index[0], nav.index[-1]
    years = (t1 - t0) / YEAR
    total = v1 / v0 - 1
    try:
        cagr = (v1 / v0) ** (1 / years) - 1 if v1 > 0 else -1.0
    except OverflowError:   # a test account that lives for minutes
        cagr = float("inf")
    peak = nav.cummax()
    dd = nav / peak - 1
    max_dd = float(dd.min())
    calmar = cagr / abs(max_dd) if max_dd < 0 else np.inf
    # longest time under water (days): from the last peak to the recovery (or the end)
    under = (dd < 0).to_numpy()
    longest = 0.0
    if under.any():
        t = nav.index.as_unit("ns").asi8  # the index unit can be us (pandas 3); the day divisor below is in ns
        u = np.concatenate(([False], under, [False])).astype(np.int8)
        st = np.flatnonzero(np.diff(u) == 1)
        en = np.flatnonzero(np.diff(u) == -1)
        t_start = t[np.maximum(st - 1, 0)]
        t_end = t[np.minimum(en, len(t) - 1)]
        longest = float(((t_end - t_start) / 86_400e9).max())
    daily = nav.resample("1D", closed="right", label="right").last().dropna()
    if len(daily) == 0 or daily.index[0] > t0:
        daily = pd.concat([pd.Series([v0], index=pd.DatetimeIndex([t0])), daily])
    dr = daily.pct_change().dropna()
    sd = dr.std()
    sharpe = float(dr.mean() / sd * np.sqrt(365)) if sd > 0 else np.nan
    dn = np.sqrt((np.minimum(dr, 0) ** 2).mean())
    sortino = float(dr.mean() / dn * np.sqrt(365)) if dn > 0 else np.nan
    yr = {}
    for y in range(t0.year, t1.year + 1):
        a_ = max(t0, pd.Timestamp(f"{y}-01-01", tz="UTC"))
        b_ = min(t1, pd.Timestamp(f"{y + 1}-01-01", tz="UTC"))
        if b_ > a_:
            va, vb = nav.asof(a_), nav.asof(b_)
            yr[str(y)] = float(vb / va - 1) if va > 0 else np.nan
    monthly = _period_returns(nav, "MS")
    return {
        "start": str(t0), "end": str(t1), "years": float(years),
        "final_nav": v1, "total_return": float(total), "cagr": float(cagr), "max_dd": max_dd,
        "calmar": float(calmar), "sharpe": sharpe, "sortino": sortino,
        "g1_pass": bool(max_dd > -0.35), "longest_dd_days": float(longest),
        "worst_month": float(monthly.min()) if len(monthly) else np.nan,
        "best_month": float(monthly.max()) if len(monthly) else np.nan,
        "pct_months_up": float((monthly > 0).mean()) if len(monthly) else np.nan,
        "per_year": yr,
    }


def compute_metrics(r) -> dict:
    nav = r.nav
    base = nav_metrics(nav)
    v0, v1, years = float(nav.iloc[0]), float(nav.iloc[-1]), base["years"]
    ep = _episodes(r)
    n_tr = len(ep)
    gp = float(ep.loc[ep.pnl > 0, "pnl"].sum()) if n_tr else 0.0
    gl = float(-ep.loc[ep.pnl < 0, "pnl"].sum()) if n_tr else 0.0
    traded = float((r.fills["dq"].abs() * r.fills["price"]).sum())
    fees = float(r.fills["fee"].sum())
    funding = float(r.funding_paid.to_numpy().sum())
    in_mkt = (r.positions != 0).any(axis=1)
    recon = (float(ep["pnl"].sum()) if n_tr else 0.0) - (v1 - v0)
    return {**{k: v for k, v in base.items() if k != "per_year"},
        "n_trades": int(n_tr), "trades_per_week": float(n_tr / (years * 365.25 / 7)),
        "win_rate": float((ep.pnl > 0).mean()) if n_tr else np.nan,
        "profit_factor": float(gp / gl) if gl > 0 else (np.inf if gp > 0 else np.nan),
        "avg_trade_ret": float(ep["ret"].mean()) if n_tr else np.nan,
        "avg_hold_hours": float(ep["bars"].mean() * (r.bar / pd.Timedelta("1h"))) if n_tr else np.nan,
        "long_share": float((ep.side == "long").mean()) if n_tr else np.nan,
        "n_fills": int(len(r.fills)), "exposure": float(in_mkt.mean()),
        "avg_gross": float(r.gross.mean()), "max_gross_seen": float(r.gross.max()),
        "time_at_cap": float((r.gross >= 0.95 * r.max_gross).mean()),
        "turnover_per_year": float(traded / nav.mean() / years) if years > 0 else np.nan,
        "fees_paid": fees, "funding_paid": funding, "fee_rate": r.fee_rate,
        "per_year": base["per_year"], "blown": r.counters["blown"], "capped_closes": r.counters["capped_closes"],
        "prelisting_weights": r.counters["prelisting_weights"], "deferred_orders": r.counters["deferred_orders"],
        "reconcile_err": float(recon),
    }


def trades_table(r) -> pd.DataFrame:
    return _episodes(r)
