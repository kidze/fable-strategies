"""R12: anatomy of the lead score (flow level + flow vs own level + low funding), daily bars, dev.
A. long basket and short basket against the universe average, per year (which side carries the edge)
B. the three parts as separate books: their correlation
C. signal half-life: spread of forward returns by score quintile at horizons 1..60 days
D. by coin age and by liquidity band
E. two alternative flow measures (consistency t-stat; net flow relative to open interest)"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fable  # noqa: F401,E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from fable.data import load_d1x  # noqa: E402
from fable.xs import combo, score_book, slots, table, tranche, universe, xrank  # noqa: E402

pd.set_option("display.width", 250, "display.max_rows", 200, "display.max_columns", 40)
p = load_d1x(dev=True, fields=["qvol", "tbq", "fund_cum", "oi_usd"])
c = p.close
ret = c.pct_change()
u = universe(p, 100, 30)
imb = 2 * p.tbq / p.qvol.replace(0, np.nan) - 1
lvl = imb.rolling(30, min_periods=15).mean()
abn = lvl - imb.rolling(180, min_periods=60).mean()
fc = p.fund_cum.ffill()
carry = -(fc - fc.shift(7)) / 7
R = {"lvl": xrank(lvl, u), "abn": xrank(abn, u), "carry": xrank(carry, u)}
S = combo(list(R.values()))
S0 = "2021-01-01"

print("A. baskets vs the universe average (annualised mean daily excess return, before costs and funding)")
P = slots(S, k=30)
Wl, Ws = P.clip(lower=0) * 2, (-P.clip(upper=0)) * 2          # each sums to 1
um = ret.where(u.shift(1, fill_value=False)).mean(axis=1)
rl = (Wl.shift(1) * ret).sum(axis=1) - um
rs = (Ws.shift(1) * ret).sum(axis=1) - um
fund_d = fc.diff()
fl = -(Wl.shift(1) * p.fund_charge).sum(axis=1)
fs = (Ws.shift(1) * p.fund_charge).sum(axis=1)
rows = []
for y in ("2021", "2022", "2023", "2024", "2025", slice(S0, None)):
    a, b = rl.loc[y], rs.loc[y]
    rows.append({"period": y if isinstance(y, str) else "all", "long - mkt": a.mean() * 365, "t": a.mean() / a.std() * np.sqrt(len(a)),
                 "short - mkt": b.mean() * 365, "t ": b.mean() / b.std() * np.sqrt(len(b)),
                 "funding recv long": fl.loc[y].mean() * 365, "funding recv short": fs.loc[y].mean() * 365,
                 "mkt": um.loc[y].mean() * 365})
print(pd.DataFrame(rows).round(2).to_string(index=False))

print("\nB. the three parts as separate K=30 books: daily return correlation, and each alone")
navs, rows = {}, []
for k, r in R.items():
    b = score_book(tranche(slots(r, k=30), 7), p, label=k)
    rows.append(b)
    navs[k] = b["_res"].nav.pct_change()
b = score_book(tranche(slots(S, k=30), 7), p, label="all three")
rows.append(b)
print(pd.DataFrame(navs).corr().round(2).to_string())
cols = ["case", "cagr", "max_dd", "calmar", "sharpe", "turn", "cagr_x5", "price", "fund", "long", "short", "y21", "y22", "y23", "y24", "y25"]
print(table(rows)[cols].round(2).to_string(index=False))

print("\nC. half-life: top-30 minus bottom-30 mean forward return by horizon (per day held, bps), from", S0)
Pn = P.loc[S0:]
out = []
for h0, h1 in ((0, 1), (1, 3), (3, 7), (7, 14), (14, 30), (30, 60), (60, 90)):
    f = (c.shift(-h1) / c.shift(-h0) - 1)
    sp = (Pn * f.loc[S0:]).sum(axis=1) / (h1 - h0)          # P has +0.5 / -0.5 a side: spread/2 per day
    out.append({"days after signal": f"{h0}-{h1}", "spread per day bps": sp.mean() * 2 * 1e4, "t (approx)": sp.mean() / sp.std() * np.sqrt(len(sp.dropna()) / max(1, h1 - h0))})
print(pd.DataFrame(out).round(2).to_string(index=False))

print("\nD. by age and liquidity (score ranked inside each group, K = 20% of the group)")
age = p.valid.cumsum()
rows = []
for name, uu in (("age 30-180d", u & (age < 180)), ("age 180-365d", u & (age >= 180) & (age < 365)), ("age > 365d", u & (age >= 365)),
                 ("liq rank 1-30", u & (p.liq_rank <= 30)), ("liq rank 31-60", u & (p.liq_rank > 30) & (p.liq_rank <= 60)),
                 ("liq rank 61-100", u & (p.liq_rank > 60))):
    Sg = combo([xrank(lvl, uu), xrank(abn, uu), xrank(carry, uu)])
    n = int(uu.loc[S0:].sum(axis=1).median())
    rows.append(score_book(tranche(slots(Sg, frac=0.25, min_n=8), 7), p, label=f"{name} (median {n} coins)"))
print(table(rows)[cols].round(2).to_string(index=False))

print("\nE. other flow measures in place of the level term (with abn + carry kept), K=30")
tstat = imb.rolling(30, min_periods=15).mean() / imb.rolling(30, min_periods=15).std().replace(0, np.nan)
posshare = (imb > 0).where(imb.notna()).rolling(30, min_periods=15).mean()
netflow_oi = ((2 * p.tbq - p.qvol).rolling(30, min_periods=15).sum()) / p.oi_usd.rolling(30, min_periods=15).mean().replace(0, np.nan)
rows = []
for name, f in (("level (base)", lvl), ("consistency t-stat", tstat), ("share of buy-heavy days", posshare), ("net flow / open interest (from 2022)", netflow_oi)):
    Sx = combo([xrank(f, u), R["abn"], R["carry"]])
    st = "2022-03-01" if "open interest" in name else S0
    rows.append(score_book(tranche(slots(Sx, k=30), 7), p, start=st, label=name))
rows.append(score_book(tranche(slots(S, k=30), 7), p, start="2022-03-01", label="level (base) from 2022-03"))
print(table(rows)[[x for x in cols if x != "y21"] + ["y21"]].round(2).to_string(index=False))
