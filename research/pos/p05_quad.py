import sys, time; sys.path.insert(0, "research/pos")
from lib import *
p = load(); F, ret = features(p)
u = uni(p, 100)
c = p.close
fc = p.fund_cum.ffill()
rows = []
R = lambda f: xrank(f, u)
fund7 = (fc - fc.shift(7)) / 7        # high = crowded long (pays)
fund30 = (fc - fc.shift(30)) / 30
# quadrants
for n in (3, 7, 30):
    ro = R(F[f"d{n}_oi_coin"]); rp = R(np.log(c).diff(n))
    for nm, s in (("oi+px", ro + rp), ("px-oi", rp - ro), ("oi*px", ro * rp)):
        for sg in (1, -1):
            rows.append(book(sg * s.where(ro.notna() & rp.notna()), p, label=f"{'+' if sg>0 else '-'}{nm} n{n}"))
# oi with funding
for n in (7, 30):
    ro = R(F[f"d{n}_oi_coin"]); rf = R(fund7)
    for sg in (1, -1):
        rows.append(book(sg * combo([ro, rf]), p, label=f"{'+' if sg>0 else '-'}oi{n}+fund7"))
    rows.append(book(combo([ro, -rf]), p, label=f"+oi{n} -fund7"))
    rows.append(book(combo([-ro, rf]), p, label=f"-oi{n} +fund7"))
# crowd composites
g = R(F["glob_lvl"]); g7 = R(F["glob_lvl7"]); ta = R(F["tacc_lvl7"]); tp = R(F["tpos_lvl7"])
gap = R(F["tpos_gap7"]); gz = R(F["glob_z90"])
rows.append(book(-combo([g7, ta, tp]), p, label="-(glob+tacc+tpos lvl7)"))
rows.append(book(-combo([g7, ta]), p, label="-(glob+tacc lvl7)"))
rows.append(book(combo([-g7, gap]), p, label="-glob7 + tpos_gap7"))
rows.append(book(combo([-g7, -gz]), p, label="-glob7 -glob_z90"))
rows.append(book(combo([-g7, -R(fund7)]), p, label="-glob7 -fund7(crowd long)"))
rows.append(book(combo([-g7, -R(fund7), -R(F["d30_oi_coin"])]), p, label="-glob7 -fund7 -oi30c"))
rows.append(book(combo([-g7, -R(F["d30_oi_coin"])]), p, label="-glob7 -oi30c"))
rows.append(book(combo([-g7, R(-fund7)]), p, label="-glob7 + carry7 (same as -fund)"))
rows.append(book(-R(fund7), p, label="-fund7 alone"))
rows.append(book(-R(fund30), p, label="-fund30 alone"))
t = table(rows); t.to_csv("results/pos/p05_quad.csv", index=False)
print(len(rows), "variants"); print(t[COLS].round(2).to_string(index=False))
