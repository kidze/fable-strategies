from lib import *
from fable.xs import every, tranche
p = load()
rows = []
base = dict(top=30, kind="ret", mode="bear", looks=(10,20,30,50), br=0.4, bandtol=0.005)
def go(label, W=None, **kw):
    cfg = {**base, **kw}
    rows.append(row(build(p, **cfg) if W is None else W, p, label, full=True))
go("REF top30 ret10-50 bear br.4 band.005")
go("REF no band", bandtol=0.0)
go("REF kind mix", kind="mix")
go("REF kind don", kind="don")
go("REF top50", top=50)
go("REF top20", top=20)
W0 = build(p, **base)
for k in (3, 7):
    for off in range(0, k, 2 if k == 7 else 1):
        go(f"re-set every {k}d off {off}", W=every(W0, k, off))
go("tranche 3", W=tranche(W0, 3))
go("tranche 7", W=tranche(W0, 7))
for bw, rl in ((0.25, "short"), (0.5, "short"), (0.5, "ls")):
    go(f"bear {rl} x{bw}", regime_ls=rl, bear_w=bw)
bump(len(rows))
T = tab(rows); print(T.drop(columns=["top5","long","short"]))
T.to_csv("../../results/trend/t06_resize.csv", index=False)
