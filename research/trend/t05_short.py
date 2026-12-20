from lib import *
p = load()
rows = []
base = dict(top=50, kind="ret", mode="lf_bear", looks=(10,20,30,50))
def go(label, **kw):
    cfg = {**base, **kw}
    rows.append(row(build(p, **cfg), p, label, full=True))
for nm, lk in (("5-20", (5,10,20)), ("5-50", (5,10,20,30,50)), ("10-30", (10,20,30)), ("10-50", (10,20,30,50)),
               ("10-100", (10,20,30,50,100)), ("20-50", (20,30,50)), ("7-14-28-56", (7,14,28,56)), ("single 10",(10,)), ("single 30",(30,))):
    go("looks " + nm, looks=lk)
for kind in ("ema", "don", "tsz"):
    go(f"kind {kind}", kind=kind)
for mode, rl in (("lf", "ls"), ("ls", "ls"), ("ls_bear", "ls"), ("ls_bear", "short"), ("lf_bear", "short"), ("so", "ls")):
    go(f"mode {mode}/{rl}", mode=mode, regime_ls=rl)
for top in (10, 20, 30): go(f"top {top}", top=top)
for bt in (50, 150): go(f"btc trend {bt}", bt=bt)
go("band .005", bandtol=0.005)
go("band .005 + breadth .4", bandtol=0.005, br=0.4)
go("breadth .4", br=0.4)
go("bt50 + band + breadth", bt=50, bandtol=0.005, br=0.4)
go("equal weight", vs=False)
bump(len(rows))
T = tab(rows); print(T.drop(columns=["top5","long","short"]))
T.to_csv("../../results/trend/t05_short.csv", index=False)
