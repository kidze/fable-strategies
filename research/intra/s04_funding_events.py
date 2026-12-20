from common import *
import warnings; warnings.filterwarnings("ignore")
cs = ever_top(50)
print(len(cs))
p = hp(["liq_rank","fund_charge","prem_avg","prem","fund_last","qvol"], cs, start="2020-12-01")
close = p.close.astype("float32"); valid = p.valid
fc = p.f["fund_charge"].astype("float32").fillna(0)
pa = p.prem_avg.astype("float32")
uni = (p.liq_rank <= 50) & valid
idx = p.index
N = len(cs)
settle = (fc != 0)
# interval-average premium since last settlement (known at close of t)
cs_ = pa.fillna(0).cumsum()
cnt = pa.notna().astype("float32").cumsum()
cs_at = cs_.where(settle).ffill(); cnt_at = cnt.where(settle).ffill()
# NOTE: at a settlement bar row s, the cumsum includes bar s itself; the new interval starts at s+1: fine
pred = ((cs_ - cs_at) / (cnt - cnt_at).replace(0, np.nan))
# funding formula: P + clamp(I-P, +-5bp), I = 1bp per 8h; scale by interval: use 8h-eq rates (fund_last already per-event)
I8 = 1e-4
predF = pred + (I8 - pred).clip(-5e-4, 5e-4)
hours_since = (np.arange(N)*0)  # placeholder
print("pred stats", predF.stack().describe())
# next-bar settlement + actual rate
nxt_rate = fc.shift(-1)        # funding charged on bar t+1 (held t -> t+1 close)
ret1 = close.shift(-1) / close - 1
fl = p.fund_last.astype("float32")
# how well does predF predict the actual next rate?
m = uni & (nxt_rate != 0) & predF.notna()
a = predF[m].to_numpy(); b = nxt_rate[m].to_numpy()
ok = np.isfinite(a) & np.isfinite(b)
print("n events", ok.sum(), "corr(pred, actual)", np.corrcoef(a[ok], b[ok])[0,1], "corr(last,actual)", np.corrcoef(fl[m].to_numpy()[ok], b[ok])[0,1])
print("abs rate quantiles actual", np.nanquantile(np.abs(b[ok]), [.5,.9,.99,.999]))
# event table by bucket of |pred|
yr = pd.DataFrame(np.broadcast_to(idx.year.to_numpy()[:,None], close.shape), index=idx, columns=cs)
def evt(sig, name, thr_list):
    for thr in thr_list:
        mm = m & (sig.abs() >= thr)
        s = np.sign(sig[mm].to_numpy())
        fr = nxt_rate[mm].to_numpy()
        rr = ret1[mm].to_numpy()
        ok = np.isfinite(rr)
        fund_gain = (s * fr)[ok]          # long pays positive: short(-1) gets +rate => gain = -pos*rate; pos = -s
        price = (-s * rr)[ok]
        gain = fund_gain + price          # position = -sign(sig): short high funding
        gain = np.where(True, gain, 0)
        yy = yr[mm].to_numpy()[ok]
        out = f"{name} thr {thr:.4f} n={ok.sum():6d} fund {fund_gain.mean()*1e4:6.1f}bp price {price.mean()*1e4:6.1f}bp tot {gain.mean()*1e4:6.1f}bp  hit {np.mean(gain>0):.2f} | by year "
        out += " ".join(f"{y%100}:{gain[yy==y].mean()*1e4:6.1f}({(yy==y).sum()})" for y in range(2021, 2026) if (yy==y).sum())
        print(out)
evt(predF, "predF  entry T-1", [0.0003, 0.0005, 0.001, 0.002, 0.004, 0.008])
evt(fl, "last   entry T-1", [0.0003, 0.0005, 0.001, 0.002, 0.004, 0.008])
