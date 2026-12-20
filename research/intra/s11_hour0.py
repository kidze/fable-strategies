from common import *
import warnings; warnings.filterwarnings("ignore")
cs = ever_top(30)
p = hp(["liq_rank","qvol"], cs, start="2020-12-20")
close = p.close.to_numpy(np.float64); valid = p.valid.to_numpy(); rank = p.liq_rank.to_numpy()
idx = p.index; T,N = close.shape
ret = np.full_like(close, np.nan); ret[1:] = close[1:]/close[:-1]-1
sig = pd.DataFrame(ret).rolling(24*14, min_periods=24*7).std().shift(1).to_numpy()   # hourly sigma from past 14d (all hours)
hour = idx.hour.to_numpy(); yr = idx.year.to_numpy()
rows = np.where((hour==0)&(idx>="2021-01-01"))[0]
rows = rows[rows+24 < T]
def stats(rk, label, zthr=0.0):
    x = ret[rows]; z = x/sig[rows]
    u = (rank[rows] <= rk) & valid[rows] & np.isfinite(z) & (np.abs(z) >= zthr)
    s = -np.sign(x)
    out = []
    for k in (1,2,4,8,12,16,23,24):
        f = close[rows+k]/close[rows]-1       # enter close of bar 0 (=01:00), exit k hours later
        g = (s*f)[u]
        out.append(f"k{k}:{np.nanmean(g)*1e4:5.1f}")
    # per-year at k=23
    f = close[rows+23]/close[rows]-1
    g = s*f
    yy = np.broadcast_to(yr[rows][:,None], g.shape)
    by = " ".join(f"{np.nanmean(g[u&(yy==y)])*1e4:5.1f}" for y in range(2021,2026))
    print(f"{label:28s} n={u.sum():6d} " + " ".join(out) + " | k23 by yr " + by + f" | hit {np.nanmean((g[u]>0)):.2f}")
for rk in (5, 10, 20, 30):
    stats(rk, f"rank<={rk} all")
for zt in (1, 2, 3):
    stats(20, f"rank<=20 |z|>={zt}", zt)
    stats(10, f"rank<=10 |z|>={zt}", zt)
# size of hour-0 move vs other hours
x = ret[rows]; print("mean |hour0 ret| bp rank<=20:", np.nanmean(np.abs(x[(rank[rows]<=20)]))*1e4, " | avg other hours:", np.nanmean(np.abs(ret[(rank<=20)&(hour!=0)[:,None]]))*1e4)
# up vs down
for nm, cond in (("hour0 UP", np.sign(x)>0), ("hour0 DOWN", np.sign(x)<0)):
    u = (rank[rows]<=20)&valid[rows]&cond&np.isfinite(x)
    f = close[rows+23]/close[rows]-1
    print(nm, "mean fwd23 raw bp (unsigned):", np.nanmean(f[u])*1e4, " n", u.sum())
