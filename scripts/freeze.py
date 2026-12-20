"""Write docs/FREEZE.json from DEV data only (run before the sealed year is opened).

  python scripts/freeze.py strategies/lead_flow_v1.py strategies/<sleeve2>.py ...

The first file is PRIMARY (registered at size 1.0). For every file: look-ahead check (6 cuts x 4 ways),
dev scorecard with HOURLY marks, the size that gives a 20% worst fall in dev (gross capped at 2).
FUND (rule from docs/SPEC.md): start with PRIMARY, add sleeves in order of dev Calmar when their dev
daily-return correlation with every sleeve already in is below 0.6; weights ~ 1 / dev daily volatility;
the blend scaled to a 20% worst fall in dev.
"""
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fable  # noqa: F401,E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from fable.checks import load_strategy, lookahead_check  # noqa: E402
from fable.config import DEV_START, FREEZE_FILE, H, REPO  # noqa: E402
from fable.data import load_d1x, load_h1  # noqa: E402
from fable.engine import align_weights, backtest  # noqa: E402
from fable.xs import daily_to_bars  # noqa: E402

TARGET_DD, MAX_GROSS, CORR_MAX = 0.20, 2.0, 0.6


def dd_of(w, ph, scale, reb):
    nav = backtest(w, ph, start=DEV_START, rebalance=reb, scale=scale).nav
    return float((nav / nav.cummax() - 1).min())


def scale_for(w, ph, reb, target=TARGET_DD, hi=4.0):
    if dd_of(w, ph, hi, reb) > -target:
        return hi
    lo = 0.0
    for _ in range(18):
        mid = 0.5 * (lo + hi)
        if dd_of(w, ph, mid, reb) > -target:
            lo = mid
        else:
            hi = mid
    return round(lo, 3)


def main():
    files = sys.argv[1:]
    if FREEZE_FILE.exists():
        raise SystemExit("docs/FREEZE.json already exists")
    pday = load_d1x(dev=True)
    ph = load_h1(dev=True, fields=["fund_charge"])
    cands, W, R = [], {}, {}
    for i, f in enumerate(files):
        path = REPO / f
        mod = load_strategy(path)
        if getattr(mod, "BAR", "1D") != "1D":
            raise SystemExit(f"{f}: only daily strategies are supported by this freeze")
        wd = align_weights(mod.make_weights(pday), pday)
        la = lookahead_check(mod.make_weights, pday, n_cuts=6, full=wd, verbose=False)
        if not la["pass"]:
            raise SystemExit(f"{f}: LOOK-AHEAD FAIL {la['failures'][:2]}")
        reb = getattr(mod, "REBALANCE", None)
        w = daily_to_bars(wd, ph.index, "1h")
        res = backtest(w, ph, start=DEV_START, rebalance=reb)
        m = res.metrics()
        gmax = float(m["max_gross_seen"])
        s20 = scale_for(w, ph, reb)
        size = 1.0 if i == 0 else round(min(s20, MAX_GROSS / max(gmax, 1e-9)), 3)
        daily = res.nav.resample("1D").last().pct_change().dropna()
        W[mod.NAME], R[mod.NAME] = w, daily
        cands.append({"name": mod.NAME, "file": f, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "scale": size,
                      "role": "PRIMARY" if i == 0 else "sleeve", "rebalance": reb, "lookahead": "pass (6 cuts x cut/random/up/down)",
                      "dev_hourly_marks": {"cagr": m["cagr"], "max_dd": m["max_dd"], "calmar": m["calmar"], "sharpe": m["sharpe"],
                                           "per_year": m["per_year"], "max_gross_seen": gmax, "scale_for_20pct_fall": s20,
                                           "daily_vol": float(daily.std())}})
        print(f"{mod.NAME:24s} look-ahead ok | dev (hourly marks, size 1): CAGR {m['cagr']:+.1%} DD {m['max_dd']:.1%} Calmar {m['calmar']:.2f} "
              f"Sharpe {m['sharpe']:.2f} | 20%-fall size {s20} | registered size {size}", flush=True)
    R = pd.DataFrame(R)
    corr = R.corr()
    print("\ndev daily-return correlation\n", corr.round(2).to_string())
    names = [c["name"] for c in cands]
    order = [names[0]] + sorted(names[1:], key=lambda n: -next(c for c in cands if c["name"] == n)["dev_hourly_marks"]["calmar"])
    inc = []
    for n in order:
        if all(abs(corr.loc[n, k]) < CORR_MAX for k in inc):
            inc.append(n)
    inv = {n: 1.0 / R[n].std() for n in inc}
    tot = sum(inv.values())
    parts = {n: inv[n] / tot for n in inc}
    blend = sum(W[n] * parts[n] for n in inc)
    fs = scale_for(blend, ph, "1D", hi=8.0)
    parts = {n: round(parts[n] * fs, 4) for n in inc}
    mf = backtest(sum(W[n] * parts[n] for n in inc), ph, start=DEV_START, rebalance="1D").metrics()
    print(f"\nFUND parts (size of each sleeve inside the fund): {parts}\n  dev (hourly marks): CAGR {mf['cagr']:+.1%} DD {mf['max_dd']:.1%} "
          f"Calmar {mf['calmar']:.2f} Sharpe {mf['sharpe']:.2f} max gross {mf['max_gross_seen']:.2f} | "
          + " ".join(f"{y[2:]}:{v:+.0%}" for y, v in mf["per_year"].items()))
    fz = {"frozen_at": str(pd.Timestamp.now(tz="UTC")), "H": str(H), "dev_start": str(DEV_START), "rules": "docs/SPEC.md",
          "pass_rule": {"return_gt": 0.0, "sharpe_ge": 0.5, "max_dd_ge": -0.25, "return_2x_fees_gt": 0.0, "return_without_5_best_coins_gt": 0.0, "line5_needs_coins": 10},
          "candidates": cands, "blends": [{"name": "FUND", "parts": parts, "rebalance": "1D",
                                           "dev_hourly_marks": {"cagr": mf["cagr"], "max_dd": mf["max_dd"], "calmar": mf["calmar"],
                                                                "sharpe": mf["sharpe"], "per_year": mf["per_year"]}}],
          "dev_correlation": {a: {b: float(corr.loc[a, b]) for b in names} for a in names}}
    FREEZE_FILE.write_text(json.dumps(fz, indent=1, default=str), encoding="utf-8")
    print("\nwritten", FREEZE_FILE)


if __name__ == "__main__":
    main()
