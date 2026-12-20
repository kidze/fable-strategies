"""R06: robustness battery of the flow+funding long-short on daily bars (account engine, fees + funding).
BASE (fixed before looking): score = rank(30d taker imbalance) + rank(-30d funding), top-100 liquid coins older
than 30 days, long top fifth / short bottom fifth, equal weights, gross 1, re-set every 7 days.
One dimension is changed at a time. Dev only."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fable  # noqa: F401,E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from fable.data import load_d1  # noqa: E402
from fable.engine import backtest  # noqa: E402
from fable.research import _rank_rows  # noqa: E402

pd.set_option("display.width", 250, "display.max_rows", 400, "display.max_columns", 40)
p = load_d1(dev=True)
age = p.valid.cumsum()
c, qv = p.close, p.qvol
r = c.pct_change()
imb = 2 * p.tbq / qv.replace(0, np.nan) - 1
fd = p.fund_1d
S = "2021-01-01"
vol30 = np.log(c).diff().rolling(30, min_periods=15).std()


def rk(f, u):
    a = f.to_numpy(float).copy(); a[~(u.to_numpy() & np.isfinite(a))] = np.nan
    return pd.DataFrame(_rank_rows(a), index=f.index, columns=f.columns)


def book(n_imb=30, n_fund=30, top=100, min_age=30, q=0.2, hold=7, off=0, weight="equal", lag=0, parts=("imb", "fund"),
         cap=None, long_only=False, short_only=False):
    u = (p.liq_rank <= top) & (age >= min_age) & p.valid
    sc = []
    if "imb" in parts:
        sc.append(rk(imb.rolling(n_imb, min_periods=n_imb // 2).mean(), u))
    if "fund" in parts:
        sc.append(rk(-fd.rolling(n_fund, min_periods=n_fund // 2).mean(), u))
    score = sum(sc) / len(sc)
    a = score.to_numpy(float)
    rr = _rank_rows(a) + 0.5
    n = np.isfinite(a).sum(axis=1, keepdims=True)
    topm = (rr > 1 - q) & (n >= 10)
    botm = (rr <= q) & (n >= 10)
    if weight == "equal":
        wl, ws = topm.astype(float), botm.astype(float)
    else:  # inverse 30d volatility
        iv = (1.0 / vol30.clip(lower=0.01)).to_numpy(float)
        iv = np.where(np.isfinite(iv), iv, 0.0)
        wl, ws = topm * iv, botm * iv
    with np.errstate(invalid="ignore", divide="ignore"):
        wl = wl / np.maximum(wl.sum(1, keepdims=True), 1e-12)
        ws = ws / np.maximum(ws.sum(1, keepdims=True), 1e-12)
    if cap:
        wl, ws = np.minimum(wl, cap), np.minimum(ws, cap)
    w = 0.5 * wl * (0 if short_only else 1) - 0.5 * ws * (0 if long_only else 1)
    w = pd.DataFrame(w, index=c.index, columns=c.columns)
    keep = (np.arange(len(w)) % hold) == off
    w = w.where(pd.Series(keep, index=w.index), np.nan, axis=0).ffill().fillna(0.0)
    if lag:
        w = w.shift(lag).fillna(0.0)
    return w


def run(label, w, **kw):
    m = backtest(w, p, start=S, **kw).metrics()
    return {"case": label, "cagr": m["cagr"], "max_dd": m["max_dd"], "calmar": m["calmar"], "sharpe": m["sharpe"],
            "turn/yr": m["turnover_per_year"], "fund_recv%cap": -m["funding_paid"] / 1e5, **{f"y{k[2:]}": v for k, v in m["per_year"].items()}}


rows = [run("BASE", book())]
rows.append(run("BASE, 2x fees", book(), fee=0.002))
rows.append(run("BASE, no funding", book(), funding=False))
rows.append(run("BASE, filled 1 day late", book(lag=1)))
rows.append(run("BASE, filled 2 days late", book(lag=2)))
for off in range(1, 7):
    rows.append(run(f"re-set weekday offset {off}", book(off=off)))
for hold in (1, 3, 14, 30):
    rows.append(run(f"re-set every {hold}d", book(hold=hold)))
rows.append(run("re-set 7d + daily re-size to target", book(), rebalance="1D"))
for q in (0.1, 0.3, 0.4):
    rows.append(run(f"quantile {q}", book(q=q)))
for top in (30, 50, 150, 200):
    rows.append(run(f"universe top{top}", book(top=top)))
for ma in (90, 180):
    rows.append(run(f"min age {ma}d", book(min_age=ma)))
for n in (14, 21, 45, 60, 90):
    rows.append(run(f"lookbacks {n}d", book(n_imb=n, n_fund=n)))
rows.append(run("imb only", book(parts=("imb",))))
rows.append(run("fund only", book(parts=("fund",))))
rows.append(run("inverse-vol weights", book(weight="ivol")))
rows.append(run("inverse-vol + cap 4%", book(weight="ivol", cap=0.04)))
rows.append(run("long leg only (0.5 long)", book(long_only=True)))
rows.append(run("short leg only (0.5 short)", book(short_only=True)))
t = pd.DataFrame(rows)
t.to_csv("results/r06_flow_robustness_d1.csv", index=False)
print(t.round(3).to_string(index=False))

# dependence on single coins: P&L by coin for BASE
res = backtest(book(), p, start=S)
pos = res.positions
px = res.close
pnl = (pos * px.diff().shift(-1).fillna(0)).shift(1)       # P&L of the bar from contracts held over it
pnl = (pos * (px - px.shift(1))).fillna(0)
by = pnl.sum().sort_values()
tot = by.sum()
print(f"\nprice P&L total {tot:,.0f} on 100k start; coins traded {int((by != 0).sum())}")
print("5 worst coins:", {k: round(v) for k, v in by.head(5).items()})
print("5 best coins :", {k: round(v) for k, v in by.tail(5).items()})
print("share of price P&L from the 10 best coins: %.0f%%" % (by.tail(10).sum() / tot * 100))
print("worst single day: %.1f%%, best: %.1f%%" % (res.nav.pct_change().min() * 100, res.nav.pct_change().max() * 100))
