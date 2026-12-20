import sys, time; sys.path.insert(0, "research/pos")
from lib import *
p = load(); F, ret = features(p)
u = uni(p, 100)
rows = []
t0 = time.time()
# baseline flow
imb = 2 * p.tbq / p.qvol.replace(0, np.nan) - 1
lvl = imb.rolling(30, min_periods=15).mean(); abn = lvl - imb.rolling(180, min_periods=60).mean()
fc = p.fund_cum.ffill(); carry = -(fc - fc.shift(7)) / 7
flow = combo([xrank(lvl, u), xrank(abn, u), xrank(carry, u)])
rows.append(book(flow, p, label="FLOW lead"))
print(time.time() - t0)
for nm, f in F.items():
    r = xrank(f, u)
    rows.append(book(r, p, label=f"+{nm}"))
    rows.append(book(-r, p, label=f"-{nm}"))
t = table(rows); t.to_csv("results/pos/p03_engine1.csv", index=False)
print(len(rows), "variants", time.time() - t0)
print(t[COLS].round(2).to_string(index=False))
