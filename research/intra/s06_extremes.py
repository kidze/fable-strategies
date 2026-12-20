from common import *
import warnings; warnings.filterwarnings("ignore")
cs = ever_top(50)
p = hp(["liq_rank","qvol","tbq"], cs, start="2020-10-01")
close = p.close.to_numpy(np.float32); valid = p.valid.to_numpy()
uni = ((p.liq_rank <= 50).to_numpy() & valid)
qv = p.qvol.to_numpy(np.float32); tb = p.tbq.to_numpy(np.float32)
idx = p.index; T, N = close.shape
def sh(a, k):
    out = np.full_like(a, np.nan, dtype=np.float32)
    if k > 0: out[:-k] = a[k:]
    elif k < 0: out[-k:] = a[:k]
    else: out = a.copy()
    return out
ret = np.full_like(close, np.nan); ret[1:] = close[1:]/close[:-1]-1
R = pd.DataFrame(ret)
sig = R.rolling(72, min_periods=48).std().shift(1).to_numpy(np.float32)
z = ret/sig
vmed = pd.DataFrame(qv).rolling(168, min_periods=72).median().shift(1).to_numpy(np.float32)
vs = qv/vmed
imb = 2*tb/np.where(qv>0, qv, np.nan) - 1
yr = np.broadcast_to(idx.year.to_numpy()[:,None], close.shape)
okmask = uni & (idx >= "2021-01-01")[:,None] & np.isfinite(z)
fw = {h: sh(close,h)/close - 1 for h in (1,2,4,8,24)}
def report(name, cond):
    m = okmask & cond
    s = np.sign(ret[m])
    out = [f"{name:38s} n={m.sum():6d} |ret| {np.nanmean(np.abs(ret[m]))*1e4:5.0f}bp"]
    for h in (1,2,4,8,24):
        f = fw[h][m]; g = s*f; ok = np.isfinite(g)
        out.append(f"h{h}:{g[ok].mean()*1e4:6.1f}")
    y = []
    g = s*fw[4][m]; yy = yr[m]
    for Y in range(2021,2026):
        k = (yy==Y)&np.isfinite(g)
        y.append(f"{g[k].mean()*1e4:5.0f}" if k.sum()>30 else "  nan")
    print(" ".join(out), "| h4 by year", " ".join(y))
print("continuation (+) / reversal (-) mean bps of sign(ret)*fwd, raw (not market-adjusted)")
for k in (2,3,4,5,6):
    report(f"|z|>={k}", np.abs(z)>=k)
for k in (3,4,5):
    report(f"|z|>={k} & vol shock>=3", (np.abs(z)>=k)&(vs>=3))
    report(f"|z|>={k} & vol shock<1.5", (np.abs(z)>=k)&(vs<1.5))
    report(f"|z|>={k} & flow agrees (imb same sign, |imb|>.2)", (np.abs(z)>=k)&(np.sign(imb)==np.sign(ret))&(np.abs(imb)>0.2))
    report(f"|z|>={k} & flow disagrees", (np.abs(z)>=k)&(np.sign(imb)!=np.sign(ret))&(np.abs(imb)>0.2))
    report(f"|z|>={k} up only", (z>=k))
    report(f"|z|>={k} down only", (z<=-k))
# raw size thresholds
for b in (300, 500, 1000):
    report(f"|ret1h|>={b}bp", np.abs(ret)>=b/1e4)
# 4h / 24h extremes
for H in (4, 24):
    cH = pd.DataFrame(close).pct_change(H, fill_method=None).to_numpy(np.float32)
    sH = (R.rolling(72, min_periods=48).std().shift(1).to_numpy(np.float32))*np.sqrt(H)
    zH = cH/sH
    for k in (3, 4):
        m = okmask & (np.abs(zH)>=k); s = np.sign(cH[m])
        out=[f"{H}h move |z|>={k} n={m.sum():6d}"]
        for h in (1,4,8,24):
            g = s*fw[h][m]; out.append(f"h{h}:{np.nanmean(g)*1e4:6.1f}")
        print(" ".join(out))
