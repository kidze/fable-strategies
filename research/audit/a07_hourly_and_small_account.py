"""AUDIT 1b + 3e: (i) the independent account calculator (own loops, no fable.engine code) on the HOURLY
panel, where the forced re-size happens only on 00:00 UTC closes and hours can be missing; compared with
fable.engine.backtest mark by mark. (ii) The same calculator at small account sizes with Binance's
MIN_NOTIONAL (orders under it skipped unless they close a position) and LOT_SIZE step rounding.
Run: PYTHONUTF8=1 ./.venv/Scripts/python.exe research/audit/a07_hourly_and_small_account.py
"""
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import fable  # noqa: F401,E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from fable.data import load_d1x, load_h1  # noqa: E402
from fable.engine import backtest  # noqa: E402
from fable.metrics import nav_metrics  # noqa: E402
from fable.xs import daily_to_bars  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "audit"


def run(close, valid, fund, wts, forced, start_i, capital=100_000.0, fee=0.001, cap=5.0, min_not=None, step=None):
    """close/valid/fund/wts: numpy [bars x coins] (read element-wise in plain loops); forced: list of bools."""
    n, m = close.shape
    cl = close.tolist()
    va = valid.tolist()
    fu = fund.tolist()
    ww = wts.tolist()
    held = [0.0] * m
    last = [0.0] * m
    cash = capital
    marks = [capital]
    nskip = 0
    for i in range(start_i - 1, n):
        row = cl[i]
        if i >= start_i:
            eq = cash
            for c in range(m):
                if held[c] != 0.0:
                    eq += held[c] * row[c]
            fr = fu[i]
            for c in range(m):
                if held[c] != 0.0 and fr[c] != 0.0 and fr[c] == fr[c]:
                    x = held[c] * row[c] * fr[c]
                    cash -= x
                    eq -= x
            if eq <= 0:
                raise RuntimeError("blown")
        else:
            eq = capital
        if i < n - 1:
            wr = ww[i]
            tg = [0.0 if (row[c] != row[c] or wr[c] != wr[c]) else wr[c] for c in range(m)]
            g = 0.0
            for c in range(m):
                g += abs(tg[c])
            if g > cap:
                tg = [x * cap / g for x in tg]
            fz = forced[i]
            vr = va[i]
            for c in range(m):
                px = row[c]
                if px != px:
                    continue
                if not (tg[c] != last[c] or (fz and (tg[c] != 0.0 or held[c] != 0.0))):
                    continue
                if not vr[c]:
                    continue
                q = tg[c] * eq / px
                if step is not None and step[c] > 0:
                    q = math.copysign(math.floor(abs(q) / step[c] + 1e-9) * step[c], q)
                d = q - held[c]
                if min_not is not None and d != 0.0 and abs(d) * px < min_not[c] and q != 0.0:
                    nskip += 1
                    continue           # order too small: not sent (re-tried at the next forced re-size)
                if d != 0.0:
                    cash -= d * px + fee * abs(d) * px
                    held[c] = q
                last[c] = tg[c]
        if i >= start_i:
            eq = cash
            for c in range(m):
                if held[c] != 0.0:
                    eq += held[c] * row[c]
            marks.append(eq)
    return np.array(marks), nskip


def filters():
    d = json.loads((ROOT / "data" / "meta" / "exchangeInfo.json").read_text())
    mn, st = {}, {}
    for s in d["symbols"]:
        if not s["symbol"].endswith("USDT"):
            continue
        c = s["symbol"][:-4].lower()
        for f in s["filters"]:
            if f["filterType"] == "MIN_NOTIONAL":
                mn[c] = float(f["notional"])
            if f["filterType"] == "MARKET_LOT_SIZE":
                st[c] = float(f["stepSize"])
    return mn, st


def main():
    w = pd.read_parquet(OUT / "lead_v1_weights_d1.parquet")
    used = [c for c in w.columns if (w[c] != 0).any()]
    # ---- (i) hourly
    h = load_h1(dev=True, fields=["fund_charge"], coins=used, start="2020-12-01")
    wh = daily_to_bars(w[used], h.index)
    res = backtest(wh, h, start="2021-01-01", rebalance="1D")
    k0 = res.counters["k0"]
    closes = h.index + pd.Timedelta("1h")
    forced = [bool(t.hour == 0 and t.minute == 0) for t in closes]
    mine, _ = run(h.close.to_numpy(dtype=float), h.valid.to_numpy(), h.fund_charge.to_numpy(dtype=float),
                  wh.to_numpy(dtype=float), forced, k0)
    eng = res.nav.to_numpy()
    rel = np.abs(mine - eng) / np.abs(mine)
    print(f"HOURLY: {len(eng)} marks, {len(used)} coins; max rel diff {rel.max():.3e} at {res.nav.index[int(rel.argmax())]};"
          f" final engine {eng[-1]:,.4f} audit {mine[-1]:,.4f}")
    mm = nav_metrics(pd.Series(mine, index=res.nav.index))
    print(f"  audit hourly: CAGR {mm['cagr']:+.2%} maxDD {mm['max_dd']:.2%} Sharpe {mm['sharpe']:.2f}")
    del h, wh, res
    # ---- (ii) small accounts, daily panel
    p = load_d1x(dev=True)
    cl = p.close[used].to_numpy(dtype=float)
    va = p.valid[used].to_numpy()
    fu = p.fund_charge[used].to_numpy(dtype=float)
    wd = w[used].to_numpy(dtype=float)
    k0 = int(p.index.searchsorted(pd.Timestamp("2021-01-01", tz="UTC")))
    forced = [True] * len(p)
    ideal, _ = run(cl, va, fu, wd, forced, k0)
    mi = nav_metrics(pd.Series(ideal, index=pd.DatetimeIndex([p.index[k0]]).append(p.index[k0:] + p.bar)))
    print(f"\nDAILY ideal (no min order): CAGR {mi['cagr']:+.2%} maxDD {mi['max_dd']:.2%}")
    mn, st = filters()
    minv = [mn.get(c, 5.0) for c in used]
    stepv = [st.get(c, 0.0) for c in used]
    for acct in (2_000, 10_000, 100_000):
        nav, nskip = run(cl, va, fu, wd, forced, k0, capital=float(acct), min_not=minv, step=stepv)
        mt = nav_metrics(pd.Series(nav, index=pd.DatetimeIndex([p.index[k0]]).append(p.index[k0:] + p.bar)))
        print(f"account ${acct:>7,}: min-notional + lot-step -> CAGR {mt['cagr']:+.2%} maxDD {mt['max_dd']:.2%} "
              f"Sharpe {mt['sharpe']:.2f}; orders skipped {nskip}")


if __name__ == "__main__":
    main()
