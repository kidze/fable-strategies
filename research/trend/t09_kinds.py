from lib import *
p = load()
rows = []
base = dict(top=50, kind="ret", mode="bear", looks=(10,20,30,50), br=0.4, bandtol=0.005)
def go(label, **kw):
    cfg = {**base, **kw}
    rows.append(row(build(p, **cfg), p, label, full="sized"))
for k in ("ret", "ema", "don", "tsz", "mix"): go(f"top50 {k}", kind=k)
go("top50 don 10-100", kind="don", looks=(10,20,30,50,100))
go("top50 mix 7-14-28-56", kind="mix", looks=(7,14,28,56))
go("top50 ret cap .02", cap=0.02)
go("top50 ret pv .15", port_vol=0.15)
go("top50 ret bear short .25", regime_ls="short", bear_w=0.25)
go("top50 ret bt 50", bt=50)
go("top50 ret bt 150", bt=150)
go("top50 ret br .3", br=0.3)
go("top50 ret br .5", br=0.5)
go("top50 ret band .01", bandtol=0.01)
bump(len(rows))
T = tab(rows); print(T.drop(columns=["top5","long","short","gross"]))
T.to_csv("../../results/trend/t09_kinds.csv", index=False)
