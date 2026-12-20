from lib import *
import time
p = load()
rows = []
t = time.time()
for kind in ("ret", "ema", "don", "tsz"):
    for mode in ("lf", "ls", "ls_bear", "lf_bear", "so"):
        W = build(p, top=30, kind=kind, mode=mode)
        rows.append(row(W, p, f"{kind}/{mode}", full=True))
        print(kind, mode, round(time.time() - t), flush=True)
bump(len(rows))
T = tab(rows); print(T)
T.to_csv("../../results/trend/t02_families.csv", index=False)
