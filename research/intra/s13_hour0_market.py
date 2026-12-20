from common import *
import warnings; warnings.filterwarnings("ignore")
cs = ever_top(10)
p = hp(["liq_rank"], cs, start="2020-12-20")
close = p.close; rank = p.liq_rank; valid = p.valid
idx = p.index
ret = close.pct_change(fill_method=None)
u = (rank<=10)&valid
mk = ret.where(u).mean(axis=1)           # EW top-10 hour return
cum = (1+mk.fillna(0)).cumprod()
rows = np.where(idx.hour==0)[0]; rows = rows[(rows+24<len(idx))&(idx[rows]>="2021-01-01")]
x = mk.to_numpy()[rows]
sig = mk.rolling(24*14).std().shift(1).to_numpy()[rows]
cv = cum.to_numpy()
for k in (12, 16, 20, 23):
    f = cv[rows+k]/cv[rows]-1
    print(f"--- hold {k}h: EW top10 market. gross = -sign(x)*f (bp)")
    z = x/sig
    for lo, hi in ((0,0.5),(0.5,1),(1,2),(2,3),(3,99)):
        m = (np.abs(z)>=lo)&(np.abs(z)<hi)
        g = -np.sign(x[m])*f[m]
        yy = idx[rows][m].year
        print(f"  |z| in [{lo},{hi}) n={m.sum():5d} mean {g.mean()*1e4:6.1f}bp med {np.median(g)*1e4:6.1f} hit {np.mean(g>0):.2f} std {g.std()*1e4:5.0f} | by yr " + " ".join(f"{g[yy==y].mean()*1e4:6.1f}({(yy==y).sum()})" for y in range(2021,2026)))
# also BTC alone
b = ret["btc"].to_numpy()[rows]; bc = (1+ret["btc"].fillna(0)).cumprod().to_numpy()
f = bc[rows+23]/bc[rows]-1
for sgn, nm in ((1,"UP"),(-1,"DOWN")):
    m = np.sign(b)==sgn
    print("BTC hour0", nm, "n", m.sum(), "mean next-23h", f[m].mean()*1e4, "median", np.median(f[m])*1e4)
