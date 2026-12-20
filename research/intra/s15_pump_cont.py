from common import *
import warnings; warnings.filterwarnings("ignore")
cs = ever_top(50)
p = hp(["liq_rank","qvol","fund_charge"], cs, start="2020-10-01")
close = p.close.to_numpy(np.float32); valid = p.valid.to_numpy()
rank = p.liq_rank.to_numpy(); uni = (rank<=50)&valid
fc = np.nan_to_num(p.f["fund_charge"].to_numpy(np.float32))
qv = p.qvol.to_numpy(np.float32)
idx = p.index; T,N = close.shape
def sh(a,k):
    out = np.full_like(a, np.nan); out[:-k]=a[k:]; return out
ret = np.full_like(close, np.nan); ret[1:] = close[1:]/close[:-1]-1
mkt = np.nanmedian(np.where(uni, ret, np.nan), axis=1)
idio = ret - mkt[:,None]
sig = pd.DataFrame(idio).rolling(72, min_periods=48).std().shift(1).to_numpy(np.float32)
z = idio/sig
vmed = pd.DataFrame(qv).rolling(168, min_periods=72).median().shift(1).to_numpy(np.float32)
vs = qv/vmed
yr = np.broadcast_to(idx.year.to_numpy()[:,None], close.shape)
base = uni & (idx>="2021-01-01")[:,None] & np.isfinite(z)
cumfc = np.cumsum(fc, axis=0)
def dedupe(ev, gap):
    """keep the first event per coin; then none within `gap` bars after a kept one"""
    keep = np.zeros_like(ev)
    last = np.full(N, -10**9)
    for t in np.where(ev.any(1))[0]:
        for c in np.where(ev[t])[0]:
            if t - last[c] >= gap:
                keep[t,c] = True; last[c] = t
    return keep
def rep(name, ev, side, holds=(4,8,24,48), gap=24, cost=0.0020):
    ev = dedupe(ev, gap)
    s = side
    out = [f"{name:36s} n={ev.sum():5d}"]
    for h in holds:
        f = sh(close,h)/close - 1
        fund = cumfc[np.minimum(np.arange(T)+h, T-1)] - cumfc     # funding rate sum over (t, t+h]
        m = ev & np.isfinite(f)
        hedge = np.nanmedian(np.where(uni, f, np.nan), axis=1)[:,None]
        g_raw = s*f[m] - s*fund[m]            # long pays +funding => position s: pnl = s*(ret - fund)
        g_hed = s*(f - hedge)[m] - s*fund[m]
        yy = yr[m]
        by = " ".join(f"{g_raw[yy==y].mean()*1e4:5.0f}" for y in range(2021,2026) if (yy==y).sum()>10)
        out.append(f"h{h}: raw {g_raw.mean()*1e4:5.0f} med {np.median(g_raw)*1e4:5.0f} hedged {g_hed.mean()*1e4:5.0f} hit {np.mean(g_raw>cost):.2f}  yr[{by}]")
    print(" | ".join(out), flush=True)
for k in (3,4,5):
    rep(f"pump idio z>={k} LONG", base & (z>=k), +1)
    rep(f"pump idio z>={k} & vshock>=3 LONG", base & (z>=k) & (vs>=3), +1)
    rep(f"pump idio z>={k} & vshock<2 LONG", base & (z>=k) & (vs<2), +1)
    rep(f"drop idio z<=-{k} LONG(bounce)", base & (z<=-k), +1)
    rep(f"drop idio z<=-{k} SHORT(cont)", base & (z<=-k), -1)
