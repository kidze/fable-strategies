from common import *
import warnings; warnings.filterwarnings("ignore")
cs = ever_top(50)
p = hp(["liq_rank","qvol"], cs, start="2020-10-01")
close = p.close.to_numpy(np.float32); valid = p.valid.to_numpy()
rank = p.liq_rank.to_numpy()
uni = ((rank <= 50) & valid)
idx = p.index; T, N = close.shape
def sh(a, k):
    out = np.full_like(a, np.nan, dtype=np.float32)
    if k > 0: out[:-k] = a[k:]
    elif k < 0: out[-k:] = a[:k]
    return out
ret = np.full_like(close, np.nan); ret[1:] = close[1:]/close[:-1]-1
ru = np.where(uni, ret, np.nan)
mkt = np.nanmedian(ru, axis=1)           # cross-sectional median return per hour (market)
idio = ret - mkt[:,None]
sig = pd.DataFrame(idio).rolling(72, min_periods=48).std().shift(1).to_numpy(np.float32)
z = idio/sig
yr = np.broadcast_to(idx.year.to_numpy()[:,None], close.shape)
okm = uni & (idx >= "2021-01-01")[:,None] & np.isfinite(z)
mk_f = {h: np.array([np.nan]*T, dtype=np.float32) for h in (1,2,4,8,24)}
fwr = {}
for h in (1,2,4,8,24):
    f = sh(close,h)/close-1
    fu = np.where(uni, f, np.nan)
    fwr[h] = f - np.nanmedian(fu, axis=1)[:,None]      # idio forward (hedged with the cross-section median)
    fwr[(h,'raw')] = f
def report(name, cond, kind="idio"):
    m = okm & cond
    s = np.sign(idio[m])
    out = [f"{name:34s} n={m.sum():6d} |idio| {np.nanmean(np.abs(idio[m]))*1e4:5.0f}bp"]
    for h in (1,2,4,8,24):
        f = fwr[h][m] if kind=="idio" else fwr[(h,'raw')][m]
        g = s*f; out.append(f"h{h}:{np.nanmean(g)*1e4:6.1f}")
    g = s*fwr[4][m]; yy = yr[m]; y=[]
    for Y in range(2021,2026):
        k = (yy==Y)&np.isfinite(g)
        y.append(f"{g[k].mean()*1e4:5.0f}" if k.sum()>30 else "  nan")
    print(" ".join(out), "| h4 by yr", " ".join(y))
print("sign(idio)*fwd (idio-hedged forward). negative = reversal")
for k in (3,4,5,6):
    report(f"idio |z|>={k}", np.abs(z)>=k)
    report(f"idio z<=-{k} (drops)", z<=-k)
    report(f"idio z>=+{k} (pumps)", z>=k)
for b in (500, 1000, 1500):
    report(f"|idio|>={b}bp", np.abs(idio)>=b/1e4)
    report(f"idio<=-{b}bp", idio<=-b/1e4)
    report(f"idio>=+{b}bp", idio>=b/1e4)
# top-25 only at the time
u25 = (rank<=25)
report("idio|z|>=4 & rank<=25", (np.abs(z)>=4)&u25)
report("idio|z|>=3 & rank<=25", (np.abs(z)>=3)&u25)
report("idio z<=-3 & rank<=25", (z<=-3)&u25)
