import sys, time; sys.path.insert(0, "research/pos")
from lib import *
p = load(); F, ret = features(p)
u = uni(p, 100)
imb = 2 * p.tbq / p.qvol.replace(0, np.nan) - 1
lvl = imb.rolling(30, min_periods=15).mean(); abn = lvl - imb.rolling(180, min_periods=60).mean()
fc = p.fund_cum.ffill(); carry = -(fc - fc.shift(7)) / 7
flow = combo([xrank(lvl, u), xrank(abn, u), xrank(carry, u)])
g = xrank(-F["glob_lvl"], u)
rf = book(flow, p, label="FLOW"); rg = book(g, p, label="-glob_lvl")
a = rg["_att"]
print("glob top", a["top_names"], a["bot_names"], round(a["top5"],2), round(a["bot5"],2))
print(a["by_coin"].tail(8).round(3).to_dict()); print(a["by_coin"].head(8).round(3).to_dict())
d1 = rf["_res"].nav.pct_change().dropna(); d2 = rg["_res"].nav.pct_change().dropna()
print("daily ret corr flow vs glob", d1.corr(d2))
print("rank corr of scores (mean daily)", flow.corrwith(g, axis=1).loc[START:].mean())
# combined
rows = [rf, rg]
for w in (0.25, 0.5, 1.0, 2.0):
    rows.append(book(combo([flow, g], [1, w]), p, label=f"flow+{w}*glob"))
# 50/50 account mix of weights
Wf = tranche(slots(flow, k=20, min_n=30), 7); Wg = tranche(slots(g, k=20, min_n=30), 7)
rows.append(score_book(0.5 * Wf + 0.5 * Wg, p, start=START, label="0.5W flow +0.5W glob"))
t = table(rows); print(t[COLS].round(2).to_string(index=False))
# corr by year
x = pd.concat([d1, d2], axis=1, keys=["f", "g"]); print(x.groupby(x.index.year).apply(lambda z: z.f.corr(z.g)).round(2).to_dict())
