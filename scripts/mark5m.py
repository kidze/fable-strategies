"""Re-run a DAILY strategy as ONE account marked on every 5-minute close (the owner's board standard).

  python scripts/mark5m.py strategies/<file>.py [--scale 1.0] [--sealed]

The daily weights (decided at 00:00 UTC) are placed on the 5-minute grid; funding is charged in the
5-minute bar of its settlement. To keep memory small the account is run year by year: each year opens
with the value the year before ended with and takes that day's targets at once (it pays the entry fee
again, so the result is slightly conservative). --sealed also covers the last 12 months and is allowed
only after docs/FREEZE.json exists.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fable  # noqa: F401,E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from fable.checks import load_strategy  # noqa: E402
from fable.config import DEV_START, FREEZE_FILE, H, STORE  # noqa: E402
from fable.data import load_d1x, load_fund_charge, no_funding_when_dead  # noqa: E402
from fable.engine import align_weights, backtest  # noqa: E402
from fable.panel import Panel  # noqa: E402
from fable.xs import daily_to_bars  # noqa: E402

BAR = pd.Timedelta("5min")


def panel_5m(coins, t0, t1, dev):
    grid = pd.date_range(t0, t1 - BAR, freq="5min", tz="UTC")
    lo, hi = int(t0.timestamp() * 1000), int(t1.timestamp() * 1000)
    cl = {}
    for c in coins:
        df = pd.read_parquet(STORE / "kl5m" / f"{c.upper()}USDT.parquet", columns=["open_time", "close", "count"],
                             filters=[("open_time", ">=", lo), ("open_time", "<", hi)])
        df = df[df["count"] > 0]                               # zero-trade candles are not bars
        s = pd.Series(df["close"].to_numpy(), index=pd.to_datetime(df["open_time"], unit="ms", utc=True))
        cl[c] = s[~s.index.duplicated()].reindex(grid)
    raw = pd.DataFrame(cl)
    present = raw.notna()
    # a coin listed before the window but with no bar yet in it is carried at its first price backwards = not tradable
    close = raw.ffill()
    fc = no_funding_when_dead(load_fund_charge(coins, grid, BAR, dev=dev), present)
    return Panel({"close": close, "valid": present, "fund_charge": fc}, "5min")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("file")
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--sealed", action="store_true")
    ap.add_argument("--start", default=str(DEV_START.date()))
    a = ap.parse_args()
    if a.sealed and not FREEZE_FILE.exists():
        raise SystemExit("sealed data needs docs/FREEZE.json")
    dev = not a.sealed
    pday = load_d1x(dev=dev)
    mod = load_strategy(a.file)
    wd = align_weights(mod.make_weights(pday), pday) * a.scale
    end = pday.index[-1] + pd.Timedelta("1D")
    start = pd.Timestamp(a.start, tz="UTC")
    cap, navs = 100_000.0, []
    y0 = start
    while y0 < end:
        y1 = min(pd.Timestamp(f"{y0.year + 1}-01-01", tz="UTC"), end)
        t0 = y0 - pd.Timedelta("2D")                          # two days of bars before the account opens
        wseg = wd.loc[(wd.index >= t0 - pd.Timedelta("1D")) & (wd.index < y1)]
        coins = [c for c in wseg.columns if (wseg[c] != 0).any()]
        p5 = panel_5m(coins, t0, y1, dev)
        w5 = daily_to_bars(wseg[coins], p5.index, "5min")
        res = backtest(w5, p5, start=y0, end=y1, capital=cap, rebalance="1D", light=True)
        nav = res.nav
        navs.append(nav if not navs else nav.iloc[1:])
        cap = float(nav.iloc[-1])
        dd = float((nav / nav.cummax() - 1).min())
        print(f"{y0.date()} -> {y1.date()}: {len(coins)} coins, return {nav.iloc[-1] / nav.iloc[0] - 1:+.1%}, worst fall inside {dd:.1%}, "
              f"worst 5 minutes {nav.pct_change().min():+.2%}, deferred orders {res.counters['deferred_orders']}", flush=True)
        y0 = y1
    nav = pd.concat(navs)
    years = (nav.index[-1] - nav.index[0]) / pd.Timedelta(days=365.25)
    cagr = (nav.iloc[-1] / nav.iloc[0]) ** (1 / years) - 1
    dd = nav / nav.cummax() - 1
    print(f"\n5-MINUTE MARKS {nav.index[0]} -> {nav.index[-1]}: CAGR {cagr:+.1%}  max drawdown {dd.min():.1%} (at {dd.idxmin()})  "
          f"Calmar {cagr / -dd.min():.2f}  touched -35%: {bool(dd.min() <= -0.35)}")
    out = Path("results") / "mark5m"
    out.mkdir(parents=True, exist_ok=True)
    nav.resample("1h").last().to_frame("nav").to_parquet(out / f"{Path(a.file).stem}{'_sealed' if a.sealed else ''}.parquet")
    # the headline numbers of the 5-minute series itself (the saved parquet is only an hourly sample of it)
    sm = out / "summary.json"
    d = json.loads(sm.read_text(encoding="utf-8")) if sm.exists() else {}
    d.setdefault(Path(a.file).stem, {})["sealed" if a.sealed else "dev"] = {
        "from": str(nav.index[0]), "to": str(nav.index[-1]), "scale": a.scale, "cagr": float(cagr), "max_dd": float(dd.min()),
        "max_dd_at": str(dd.idxmin()), "touched_35": bool(dd.min() <= -0.35)}
    sm.write_text(json.dumps(d, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
