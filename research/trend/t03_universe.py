from lib import *
import time
p = load()
rows = []
t = time.time()
for top in (10, 20, 30, 50):
    for kind in ("ret", "ema", "don"):
        for mode in ("lf", "lf_bear"):
            W = build(p, top=top, kind=kind, mode=mode)
            rows.append(row(W, p, f"top{top}/{kind}/{mode}", full="sized"))
    print(top, round(time.time() - t), flush=True)
bump(len(rows))
T = tab(rows); print(T.drop(columns=["gross","top5","long","short"]))
T.to_csv("../../results/trend/t03_universe.csv", index=False)
