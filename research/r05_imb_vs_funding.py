"""R05: is the flow factor just funding carry in disguise? Sorts on each, both, and with nearness-to-high.
Account engine on daily bars, weekly re-set, gross 1, fees + funding. Dev only."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fable  # noqa: F401,E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from fable.data import load_d1  # noqa: E402
from fable.engine import backtest  # noqa: E402
from fable.research import quantile_weights, rank_ic, fwd_ret, ic_summary, _rank_rows  # noqa: E402

pd.set_option("display.width", 250, "display.max_rows", 400, "display.max_columns", 40)
p = load_d1(dev=True)
age = p.valid.cumsum()
c, qv = p.close, p.qvol
r = c.pct_change()
imb = 2 * p.tbq / qv.replace(0, np.nan) - 1
U = {"top100": (p.liq_rank <= 100) & (age >= 30) & p.valid, "top50": (p.liq_rank <= 50) & (age >= 30) & p.valid}
S = "2021-01-01"


def rk(f, u):
    a = f.to_numpy(float).copy(); a[~(u.to_numpy() & np.isfinite(a))] = np.nan
    return pd.DataFrame(_rank_rows(a), index=f.index, columns=f.columns)


def weekly(w, k=7, off=0):
    keep = (np.arange(len(w)) % k) == off
    return w.where(pd.Series(keep, index=w.index), np.nan, axis=0).ffill().fillna(0.0)


fd = p.fund_1d
raw = {
    "imb30": imb.rolling(30, min_periods=15).mean(),
    "imb_abn": imb.rolling(30, min_periods=15).mean() - imb.rolling(180, min_periods=60).mean(),
    "-fund30": -fd.rolling(30, min_periods=15).mean(),
    "-fund7": -fd.rolling(7, min_periods=4).mean(),
    "-fund3": -fd.rolling(3, min_periods=2).mean(),
    "near_hi30": c / p.high.rolling(30, min_periods=15).max() - 1,
    "ret30": c / c.shift(30) - 1,
}
print("cross-sectional rank correlation between features (top100, mean over days 2021+):")
names = list(raw)
R = {k: rk(v, U["top100"]) for k, v in raw.items()}
cm = pd.DataFrame(index=names, columns=names, dtype=float)
for a in names:
    for b in names:
        x, y = R[a].loc[S:].to_numpy(), R[b].loc[S:].to_numpy()
        ok = np.isfinite(x) & np.isfinite(y)
        cm.loc[a, b] = np.corrcoef(x[ok], y[ok])[0, 1]
print(cm.round(2).to_string())

combos = {
    "imb30": ["imb30"], "imb_abn": ["imb_abn"], "-fund30": ["-fund30"], "-fund7": ["-fund7"], "-fund3": ["-fund3"],
    "near_hi30": ["near_hi30"], "ret30": ["ret30"],
    "imb30+fund30": ["imb30", "-fund30"], "imb_abn+fund7": ["imb_abn", "-fund7"],
    "imb30+near_hi": ["imb30", "near_hi30"], "imb30+fund30+near_hi": ["imb30", "-fund30", "near_hi30"],
    "imb_abn+imb30": ["imb_abn", "imb30"], "imb_abn+imb30+fund30+near_hi": ["imb_abn", "imb30", "-fund30", "near_hi30"],
}
rows = []
navs = {}
for uname, u in U.items():
    Rk = {k: rk(v, u) for k, v in raw.items()}
    for name, parts in combos.items():
        score = sum(Rk[k] for k in parts) / len(parts)     # NaN if any part is missing
        w = weekly(quantile_weights(score, u, 0.2) / 2)
        res = backtest(w, p, start=S)
        m = res.metrics()
        navs[(uname, name)] = res.nav
        rows.append({"u": uname, "score": name, "cagr": m["cagr"], "max_dd": m["max_dd"], "calmar": m["calmar"], "sharpe": m["sharpe"],
                     "turn/yr": m["turnover_per_year"], "fund_recv": -m["funding_paid"], **{f"y{k[2:]}": v for k, v in m["per_year"].items()}})
print()
print(pd.DataFrame(rows).round(3).to_string(index=False))

# double sort: within funding terciles, does imbalance still work?
print("\nimb30 spread inside funding terciles (top100): mean daily L-S return x365, weekly re-set, gross 1, no costs")
u = U["top100"]
ft = rk(raw["-fund30"], u) + 0.5
r1 = r.shift(-1)
for lo, hi, nm in ((0, 1 / 3, "high funding (longs pay)"), (1 / 3, 2 / 3, "mid funding"), (2 / 3, 1.01, "low/negative funding")):
    sub = u & (ft > lo) & (ft <= hi)
    w = weekly(quantile_weights(raw["imb30"], sub, 1 / 3, min_n=6) / 2)
    g = (w * r1).sum(axis=1).loc[S:]
    print(f"  {nm:28s}: {g.mean() * 365:+.3f}/yr  t={g.mean() / g.std() * np.sqrt(len(g)):.2f}  per year:", {y % 100: round(x.sum(), 2) for y, x in g.groupby(g.index.year)})
print("-fund30 spread inside imb30 terciles:")
it = rk(raw["imb30"], u) + 0.5
for lo, hi, nm in ((0, 1 / 3, "low imb (taker selling)"), (1 / 3, 2 / 3, "mid imb"), (2 / 3, 1.01, "high imb (taker buying)")):
    sub = u & (it > lo) & (it <= hi)
    w = weekly(quantile_weights(raw["-fund30"], sub, 1 / 3, min_n=6) / 2)
    g = (w * r1).sum(axis=1).loc[S:]
    print(f"  {nm:28s}: {g.mean() * 365:+.3f}/yr  t={g.mean() / g.std() * np.sqrt(len(g)):.2f}  per year:", {y % 100: round(x.sum(), 2) for y, x in g.groupby(g.index.year)})

# market exposure of the main book
nav = navs[("top100", "imb30")]
d = nav.resample("1D").last().pct_change().dropna()
btc = c["btc"].pct_change().reindex(d.index.floor("D") - pd.Timedelta("1D")).to_numpy()
alt = r.where(U["top100"]).mean(axis=1).reindex(d.index.floor("D") - pd.Timedelta("1D")).to_numpy()
ok = np.isfinite(btc) & np.isfinite(alt)
print("\nimb30 top100 book: corr with BTC daily return %.2f, with equal-weight alt return %.2f; beta to alts %.2f" % (
    np.corrcoef(d.to_numpy()[ok], btc[ok])[0, 1], np.corrcoef(d.to_numpy()[ok], alt[ok])[0, 1],
    np.cov(d.to_numpy()[ok], alt[ok])[0, 1] / np.var(alt[ok])))
