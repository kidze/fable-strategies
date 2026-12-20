import sys, time; sys.path.insert(0, "research/pos")
from lib import *
p = load(); F, ret = features(p)
imb = 2 * p.tbq / p.qvol.replace(0, np.nan) - 1
fc = p.fund_cum.ffill()
lg = lambda x: np.log(x.where(x > 0))
def scores(top):
    u = uni(p, top); R = lambda f: xrank(f, u)
    lvl = imb.rolling(30, min_periods=15).mean(); abn = lvl - imb.rolling(180, min_periods=60).mean()
    carry = -(fc - fc.shift(7)) / 7
    flow = combo([R(lvl), R(abn), R(carry)])
    cr = lambda n: combo([R(lg(p.glob_acct_lsr).rolling(n, min_periods=max(1, n//2)).mean()), R(lg(p.top_acct_lsr).rolling(n, min_periods=max(1, n//2)).mean()), R(lg(p.top_pos_lsr).rolling(n, min_periods=max(1, n//2)).mean())])
    return flow, cr
rows = []
flow, cr = scores(100)
c3 = -cr(7)
for w in (0.1, 0.15, 0.25, 0.35, 0.5, 0.75, 1.0):
    rows.append(book(combo([flow, c3], [1, w]), p, label=f"A w={w}"))
for n in (1, 3, 14):
    rows.append(book(combo([flow, -cr(n)], [1, .25]), p, label=f"A w=.25 crowd win {n}"))
for k in (10, 15, 30):
    rows.append(book(combo([flow, c3], [1, .25]), p, k=k, label=f"A K={k}"))
for h in (3, 5, 10, 14):
    rows.append(book(combo([flow, c3], [1, .25]), p, hold=h, label=f"A hold={h}"))
for t in (50, 150):
    f2, cr2 = scores(t)
    rows.append(book(combo([f2, -cr2(7)], [1, .25]), p, k=max(10, t // 5), label=f"A top{t} K={t//5}"))
rows.append(book(flow, p, k=10, label="FLOW K=10")); rows.append(book(flow, p, hold=5, label="FLOW hold5"))
for t in (50, 150):
    rows.append(book(scores(t)[0], p, k=max(10, t // 5), label=f"FLOW top{t} K={t//5}"))
# standalone crowd3
for n in (1, 3, 7, 14):
    rows.append(book(-cr(n), p, label=f"B crowd3 win{n}"))
rows.append(book(-cr(7), p, k=15, hold=5, label="B crowd3 win7 K15 h5"))
rows.append(book(-cr(7), p, k=10, hold=5, label="B crowd3 win7 K10 h5"))
t = table(rows); t.to_csv("results/pos/p08_grid.csv", index=False)
print(len(rows), "variants"); print(t[COLS].round(2).to_string(index=False))
