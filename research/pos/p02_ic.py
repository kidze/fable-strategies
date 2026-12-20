import sys; sys.path.insert(0, "research/pos")
from lib import *
from fable.research import ic_table, fwd_ret, quantile_weights, spread_stats
p = load(); F, ret = features(p)
u = uni(p, 100)
c = p.close
rows = []
hs = (1, 3, 7, 14, 30)
t = ic_table(F, c, u, horizons=hs, start=START)
t.to_csv("results/pos/p02_ic.csv", index=False)
pv = t.pivot(index="feature", columns="h", values="ic")
tv = t.pivot(index="feature", columns="h", values="t")
out = pv.round(4).join(tv.round(1), rsuffix="_t")
print(out.to_string())
