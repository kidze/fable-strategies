from fundlib2 import *
import warnings; warnings.filterwarnings("ignore")
cs = ever_top(50)
p = hp(["liq_rank","fund_charge","prem_avg","prem","fund_last","fund_cum"], cs, start="2020-11-01")
nxt, settle2 = schedule_from_cum(p.fund_cum)
sig = predicted_rate2(p.prem_avg, settle2, p.fund_last)
close = p.close.to_numpy(np.float64); valid = p.valid.to_numpy(); rank = p.liq_rank.to_numpy()
uni = (rank<=50)&valid&(p.valid.cumsum().to_numpy()>=720)
idx = p.index; T,N = close.shape
fc = np.nan_to_num(p.f["fund_charge"].to_numpy(np.float64))
nx = nxt.to_numpy(); sg = sig.to_numpy(); pa = p.prem_avg.to_numpy(); pr = p.prem.to_numpy()
yr = np.broadcast_to(idx.year.to_numpy()[:,None], close.shape)
def fwd(h):
    f = np.full_like(close, np.nan); f[:-h] = close[h:]/close[:-h]-1; return f
cumfc = np.cumsum(fc, axis=0)
def fsum(h):
    out = np.zeros_like(close); out[:-h] = cumfc[h:] - cumfc[:-h]; return out
date_ok = (idx >= "2021-01-01")[:,None]
def rep(name, x, thr, cond):
    m = uni & date_ok & cond & np.isfinite(x) & (np.abs(x) >= thr)
    s = -np.sign(x)
    out = [f"{name:34s} n={m.sum():6d}"]
    for h in (1,2,4,8,24):
        f = fwd(h); g = (s*f)[m]; fd = (-s*fsum(h))[m]   # short collects +rate: fund gain = -(position)*rate... position=s -> gain=-s*rate*... 
        ok = np.isfinite(g)
        out.append(f"h{h}: price {g[ok].mean()*1e4:6.1f} fund {fd[ok].mean()*1e4:6.1f}")
    print(" | ".join(out), flush=True)
inwin = (nx>=1)&(nx<=2)
notwin = ~inwin
for thr in (0.002, 0.004):
    rep(f"pred>={thr} ANY hour", sg, thr, np.ones_like(inwin))
    rep(f"pred>={thr} in window (d<=2)", sg, thr, inwin)
    rep(f"pred>={thr} entry d==2 only", sg, thr, nx==2)
    rep(f"pred>={thr} outside window", sg, thr, notwin)
for thr in (0.002, 0.004):
    rep(f"prem_avg(bar)>={thr} ANY", pa, thr, np.ones_like(inwin))
    rep(f"prem(close)>={thr} ANY", pr, thr, np.ones_like(inwin))
    rep(f"prem(close)>={thr} in window", pr, thr, inwin)
# sign split of window trades
for sgn, nm in ((1,"pred POS (short)"),(-1,"pred NEG (long)")):
    rep(nm+" >=0.002 d==2", sg*sgn, 0.002, (nx==2) & (np.sign(sg)==sgn))
