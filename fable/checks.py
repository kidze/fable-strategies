"""Look-ahead check and strategy scorecard.

Look-ahead check (owner's standing order: before every backtest): the strategy is run on the full
panel, then again, for each cut row, on altered copies in which every row AFTER the cut is
  (a) deleted, (b) replaced by random data (and random bars switched off / zero flows switched on),
  (c) shocked up (prices x2..4, flows x5..30, side inputs x2..4), (d) shocked down (prices /2../4,
  flows x0.02..0.2, side inputs sign-flipped). The shock factor is drawn PER COIN, so the order of
  the coins changes too (a book that ranks coins would not notice one common factor: audit finding 4).
EVERY field of the panel is altered (prices, flows, funding, positioning, premium, spot, ranks, valid).
In every copy each weight up to and including the cut row must equal the full run. Any difference
means the strategy read the future (or is not deterministic).
"""
from __future__ import annotations

import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .config import DEV_START, FEE_PER_SIDE, FEE_STRESS, LATE_STARTS
from .engine import align_weights, backtest, scale_for_dd
from .panel import PRICE, Panel

FLOWS = {"volume", "qvol", "trades", "tbq", "tbv", "rv", "rvp", "sp_qvol", "sp_tbq", "sp_trades", "nvalid"}
PRICES = set(PRICE) | {"sp_close"}
KEEP = {"valid"}


def _alter(panel: Panel, c: int, mode: str, rng) -> Panel:
    n = len(panel)
    if c >= n - 1:
        return panel
    tail = n - c - 1
    m = len(panel.coins)
    out = {}
    path = None
    if mode == "random":
        cl = panel.f["close"].to_numpy(dtype=float)
        past = np.diff(np.log(cl[max(0, c - 2000):c + 1]), axis=0)
        sig = np.nanstd(past, axis=0)
        sig = np.where(np.isfinite(sig) & (sig > 0), sig, 0.01)
        path = np.exp(np.cumsum(rng.normal(0.0, 1.0, (tail, m)) * sig, axis=0))
    kp = rng.uniform(2.0, 4.0, m)            # per-coin shock factors (prices / side inputs)
    kf = rng.uniform(5.0, 30.0, m)           # per-coin shock factors (flows)
    off = rng.random((tail, m)) < 0.04 if mode == "random" else None     # bars switched off in the future
    for name, x in panel.f.items():
        if name in KEEP:
            if mode == "random":
                v = x.to_numpy(dtype=bool, copy=True)
                v[c + 1:] &= ~off
                out[name] = pd.DataFrame(v, index=x.index, columns=x.columns)
            else:
                out[name] = x
            continue
        a = x.to_numpy(dtype=float, copy=True)
        fut = a[c + 1:]
        if mode == "random":
            if name in PRICES:
                last = a[c]
                base = np.where(np.isfinite(last), last, fut)      # coins not listed yet keep their own level
                fut = np.where(np.isfinite(fut), base * path * (1 + (0.002 * rng.random((tail, m)) if name == "high" else 0)), np.nan)
            elif name in FLOWS:
                fut = fut * rng.uniform(0.2, 3.0, (tail, m))
                zero = (fut == 0) & (rng.random((tail, m)) < 0.5)          # zero flows become non-zero ...
                fut = np.where(zero, rng.uniform(1.0, 1000.0, (tail, m)), fut)
                fut = np.where(off & np.isfinite(fut), 0.0, fut)           # ... and switched-off bars have none
            else:
                sd = np.nanstd(a[max(0, c - 5000):c + 1], axis=0)
                sd = np.where(np.isfinite(sd) & (sd > 0), sd, 1.0)
                fut = fut * rng.uniform(0.5, 1.5, (tail, m)) + rng.normal(0.0, 1.0, (tail, m)) * sd
        elif mode == "up":
            fut = fut * (kp if name in PRICES else kf if name in FLOWS else kp)
        elif mode == "down":
            fut = fut * (1.0 / kp if name in PRICES else 1.0 / kf if name in FLOWS else -kp)
        a[c + 1:] = fut
        out[name] = pd.DataFrame(a, index=x.index, columns=x.columns)
    return Panel(out, panel.bar, ext=panel.ext)


def _pick_cuts(panel: Panel, n_cuts: int, seed: int, full: pd.DataFrame) -> list[int]:
    idx = panel.index
    lo = int(idx.searchsorted(max(DEV_START, idx[0] + pd.Timedelta(days=120))))
    hi = len(idx) - 2
    rng = np.random.default_rng(seed)
    cuts = set()
    s = idx[(idx.hour == 23) & (idx >= idx[lo]) & (idx <= idx[hi])]     # the last hour of a UTC day
    if len(s):
        cuts.add(int(idx.get_loc(s[int(rng.integers(len(s)))])))
    x = full.to_numpy()
    changed = np.flatnonzero(np.any(x[1:] != x[:-1], axis=1)) + 1
    changed = changed[(changed >= lo) & (changed <= hi)]
    if len(changed):
        for c in rng.choice(changed, size=min((n_cuts + 1) // 2, len(changed)), replace=False):
            cuts.add(int(c))
    tries = 0
    while len(cuts) < n_cuts + 1 and tries < 1000 and hi > lo:
        cuts.add(int(rng.integers(lo, hi)))
        tries += 1
    return sorted(cuts)


def _compare(a: pd.DataFrame, b: pd.DataFrame, upto: int, tol: float):
    x = a.iloc[: upto + 1].to_numpy()
    y = b.iloc[: upto + 1].to_numpy()
    bad = ~np.isclose(x, y, rtol=tol, atol=tol, equal_nan=True)
    if not bad.any():
        return None
    r, c = np.argwhere(bad)[0]
    return {"time": str(a.index[r]), "coin": a.columns[c], "full_run": float(x[r, c]), "cut_run": float(y[r, c]),
            "n_bad_cells": int(bad.sum())}


def lookahead_check(make_weights, panel: Panel, n_cuts: int = 3, seed: int = 0, tol: float = 1e-9,
                    full: pd.DataFrame | None = None, verbose: bool = True,
                    modes=("cut", "random", "up", "down")) -> dict:
    if full is None:
        full = align_weights(make_weights(panel), panel)
    rng = np.random.default_rng(seed + 1)
    cuts = _pick_cuts(panel, n_cuts, seed, full)
    fails = []
    for c in cuts:
        for mode in modes:
            b = panel.head_rows(c + 1) if mode == "cut" else _alter(panel, c, mode, rng)
            w = align_weights(make_weights(b), b)
            diff = _compare(full, w, c, tol)
            tag = f"{mode} after {panel.index[c]}"
            if diff:
                fails.append({"check": tag, **diff})
            if verbose:
                print(f"  look-ahead {tag}: {'FAIL ' + json.dumps(diff) if diff else 'ok'}", flush=True)
    return {"pass": not fails, "cuts": [str(panel.index[c]) for c in cuts], "failures": fails}


def load_strategy(path):
    path = Path(path).resolve()
    name = "strat_" + "_".join(path.with_suffix("").parts[-2:]).replace("-", "_").replace(".", "_")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(path.parent))
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.path.pop(0)
    for attr in ("make_weights", "NAME", "DESCRIPTION"):
        if not hasattr(mod, attr):
            raise AttributeError(f"{path.name} must define {attr}")
    return mod


KEYS = ("cagr", "max_dd", "calmar", "sharpe", "total_return", "n_trades", "trades_per_week", "win_rate",
        "profit_factor", "avg_hold_hours", "exposure", "avg_gross", "max_gross_seen", "turnover_per_year", "fees_paid",
        "funding_paid", "worst_month", "pct_months_up", "longest_dd_days", "long_share", "g1_pass", "per_year")


def short(m: dict) -> dict:
    return {k: m[k] for k in KEYS}


def fmt(m) -> str:
    return (f"CAGR {m['cagr']:+.1%}  maxDD {m['max_dd']:.1%}  Calmar {m['calmar']:.2f}  Sharpe {m['sharpe']:.2f}  "
            f"trades {m['n_trades']} ({m['trades_per_week']:.1f}/wk)  PF {m['profit_factor']:.2f}  gross {m['avg_gross']:.2f}  "
            f"turnover {m['turnover_per_year']:.0f}x/yr")


def scorecard(weights, panel: Panel, rebalance=None, start=DEV_START, target_dd: float = 0.20, verbose: bool = True) -> dict:
    """Dev scorecard of a weight matrix: as submitted, 2x cost, sized to a 20% dev drawdown, filled one
    bar late, later starts, per year."""
    w = align_weights(weights, panel)
    base = backtest(w, panel, start=start, fee=FEE_PER_SIDE, rebalance=rebalance).metrics()
    stress = backtest(w, panel, start=start, fee=FEE_STRESS, rebalance=rebalance).metrics()
    s = scale_for_dd(w, panel, target=target_dd, start=start, rebalance=rebalance)
    sb = backtest(w, panel, start=start, scale=s, rebalance=rebalance).metrics()
    ss = backtest(w, panel, start=start, scale=s, fee=FEE_STRESS, rebalance=rebalance).metrics()
    lag = backtest(w.shift(1).fillna(0.0), panel, start=start, scale=s, rebalance=rebalance).metrics()
    late = {}
    for st in LATE_STARTS:
        m = backtest(w, panel, start=st, scale=s, rebalance=rebalance).metrics()
        late[str(st.date())] = {k: m[k] for k in ("cagr", "max_dd", "calmar", "sharpe", "total_return")}
    card = {"as_submitted": short(base), "as_submitted_2x_cost": short(stress), "scale_20dd": s,
            "sized": short(sb), "sized_2x_cost": short(ss), "sized_one_bar_late": short(lag), "late_starts": late}
    if verbose:
        print(f"as submitted     : {fmt(base)}")
        print(f"as submitted 2x  : {fmt(stress)}")
        print(f"scale for {target_dd:.0%} DD : {s:.3f}")
        print(f"sized            : {fmt(sb)}")
        print(f"sized 2x cost    : {fmt(ss)}")
        print(f"sized 1 bar late : {fmt(lag)}")
        print("per year (sized) : " + "  ".join(f"{y} {r:+.0%}" for y, r in sb["per_year"].items()))
        print("later starts     : " + "  ".join(f"{k[:4]}: {v['cagr']:+.0%}/DD {v['max_dd']:.0%}/Cal {v['calmar']:.2f}"
                                                 for k, v in late.items()))
    return card


def validate(path, panel: Panel, n_cuts: int = 6, write: bool = True) -> dict:
    """Everything run on a strategy file, on DEV data only. Writes <file>.scorecard.json."""
    path = Path(path)
    mod = load_strategy(path)
    t = time.time()
    raw = mod.make_weights(panel)
    secs = time.time() - t
    w = align_weights(raw, panel)
    problems = []
    if not np.isfinite(w.to_numpy()).all():
        problems.append("weights contain inf")
    gross = w.abs().sum(axis=1)
    if (w.abs() > 0).where(~panel.listed, False).to_numpy().any():
        problems.append("non-zero weight on a coin before its listing")
    print(f"[{mod.NAME}] make_weights {secs:.1f}s; max gross {gross.max():.2f}; in market {float((gross > 0).mean()):.1%}")
    again = align_weights(mod.make_weights(panel), panel)
    if not np.array_equal(again.to_numpy(), w.to_numpy()):
        problems.append("not deterministic")
    la = lookahead_check(mod.make_weights, panel, n_cuts=n_cuts, full=w)
    if not la["pass"]:
        problems.append("LOOK-AHEAD: weights change when future data changes")
    reb = getattr(mod, "REBALANCE", None)
    card = {"name": mod.NAME, "file": str(path), "description": mod.DESCRIPTION, "seconds_per_run": round(secs, 1),
            "rebalance": reb, "pass": not problems, "problems": problems, "lookahead": la,
            **scorecard(w, panel, rebalance=reb)}
    if write:
        path.with_suffix(".scorecard.json").write_text(json.dumps(card, indent=1, default=str))
    print(f"=== {mod.NAME}: {'PASS' if card['pass'] else 'FAIL ' + '; '.join(problems)}")
    return card
