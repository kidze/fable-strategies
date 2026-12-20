from lib import *
import time
p = load()
rows = []
base = dict(top=50, kind="ret", mode="lf_bear")
def go(label, **kw):
    cfg = {**base, **kw}
    rows.append(row(build(p, **cfg), p, label, full=True))
go("base")
go("equal weight (no vol scale)", vs=False)
for hl in (10, 40, 60): go(f"vol hl{hl}", hl=hl)
for nm, lk in (("short 10-50", (10,20,30,50)), ("mid 20-100", (20,50,100)), ("long 50-200", (50,100,150,200)), ("long 100-200", (100,150,200)),
               ("single 20", (20,)), ("single 50", (50,)), ("single 100", (100,)), ("single 200", (200,))):
    go("looks " + nm, looks=lk)
for bt in (50, 150, 200): go(f"btc trend {bt}", bt=bt)
for br in (0.3, 0.4, 0.5): go(f"lf + breadth>={br}", mode="lf", br=br)
for br in (0.4,): go(f"lf_bear + breadth>={br}", br=br)
go("min_age 30", min_age=30)
go("min_age 200", min_age=200)
for pv in (0.15, 0.25, 0.35): go(f"port vol {pv}", port_vol=pv)
for bd in (0.002, 0.005): go(f"band {bd}", bandtol=bd)
go("keep 1.5", keep=1.5)
bump(len(rows))
T = tab(rows); print(T.drop(columns=["top5","long","short"]))
T.to_csv("../../results/trend/t04_params.csv", index=False)
