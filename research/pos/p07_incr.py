import sys, time; sys.path.insert(0, "research/pos")
from lib import *
p = load(); F, ret = features(p)
u = uni(p, 100)
R = lambda f: xrank(f, u)
imb = 2 * p.tbq / p.qvol.replace(0, np.nan) - 1
lvl = imb.rolling(30, min_periods=15).mean(); abn = lvl - imb.rolling(180, min_periods=60).mean()
fc = p.fund_cum.ffill(); carry = -(fc - fc.shift(7)) / 7
flow = combo([xrank(lvl, u), xrank(abn, u), xrank(carry, u)])
fund7 = (fc - fc.shift(7)) / 7
cands = {
 "glob_lvl": -R(F["glob_lvl"]),
 "glob_lvl7": -R(F["glob_lvl7"]),
 "tacc_lvl7": -R(F["tacc_lvl7"]),
 "tpos_lvl7": -R(F["tpos_lvl7"]),
 "crowd3": -combo([R(F["glob_lvl7"]), R(F["tacc_lvl7"]), R(F["tpos_lvl7"])]),
 "tpos_gap7": R(F["tpos_gap7"]),
 "glob_z90": -R(F["glob_z90"]),
 "glob_d30": -R(F["glob_d30"]),
 "oi_d30c": -R(F["d30_oi_coin"]),
}
rf = book(flow, p, label="FLOW")
d1 = rf["_res"].nav.pct_change().dropna()
rows = [rf]; info = []
for nm, s in cands.items():
    rs = book(s, p, label=f"alone {nm}")
    d2 = rs["_res"].nav.pct_change().dropna()
    # alpha of candidate book vs flow book
    X = np.c_[np.ones(len(d1)), d1.values]; b = np.linalg.lstsq(X, d2.values, rcond=None)[0]
    res = d2.values - X @ b; se = res.std() / np.sqrt(len(d1)) / d1.std()
    info.append((nm, round(d1.corr(d2), 2), round(s.corrwith(flow, axis=1).loc[START:].mean(), 2), round(b[1], 2), round(b[0] * 365, 3), round(b[1] / se, 1)))
    for w in (0.25, 0.5, 1.0):
        if nm in ("crowd3", "glob_lvl7", "tacc_lvl7", "tpos_lvl7", "glob_z90", "glob_d30") and w == 0.5: continue
        rows.append(book(combo([flow, s], [1, w]), p, label=f"flow+{w}*{nm}"))
print(pd.DataFrame(info, columns=["cand", "dret corr", "score corr", "beta", "alpha/yr", "beta t(not alpha)"]).to_string(index=False))
t = table(rows); t.to_csv("results/pos/p07_incr.csv", index=False)
print(len(rows), "variants"); print(t[COLS].round(2).to_string(index=False))
# asymmetric: use glob only on the crowded-long (short) side or the crowd-short (long) side
g = R(F["glob_lvl"])      # + = crowded long
rows = [rf]
for w in (0.5, 1.0, 2.0):
    rows.append(book(combo([flow, -g.clip(lower=0)], [1, w]), p, label=f"flow - {w}*relu(crowded)"))
    rows.append(book(combo([flow, (-g).clip(lower=0)], [1, w]), p, label=f"flow + {w}*relu(crowd short)"))
t = table(rows); print(t[COLS].round(2).to_string(index=False))
