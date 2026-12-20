from common import *
import warnings; warnings.filterwarnings("ignore")
cs = ever_top(50)
p = hp(["liq_rank","fund_charge","fund_last"], cs, start="2020-12-01")
close = p.close.to_numpy(np.float32); valid = p.valid.to_numpy()
fc = np.nan_to_num(p.f["fund_charge"].to_numpy(np.float32))
uni = ((p.liq_rank <= 50).to_numpy() & valid)
fl = p.fund_last.to_numpy(np.float32)
idx = p.index
T, N = close.shape
def sh(a, k):   # a[t+k]
    out = np.full_like(a, np.nan)
    if k > 0: out[:-k] = a[k:]
    else: out[-k:] = a[:k] if k < 0 else a
    return out
hour = np.broadcast_to(idx.hour.to_numpy()[:,None], close.shape)
settle_next = sh(fc, 1) != 0
ret1 = sh(close,1)/close - 1
for thr in (0.001, 0.002, 0.004):
    sig = np.where(np.abs(fl) >= thr, np.sign(fl), np.nan)
    sig = np.where(uni, sig, np.nan)
    print(f"==== |fund_last| >= {thr}: enter close(t), hold h hours, short high / long low")
    for h in (1, 2, 4, 8, 16, 24, 48):
        ret = sh(close, h)/close - 1
        fsum = sum(np.nan_to_num(sh(fc, j)) for j in range(1, h+1))
        m = np.isfinite(sig) & np.isfinite(ret)
        s = sig[m]; price = -s*ret[m]; fund = s*fsum[m]
        tot = price + fund
        print(f" h={h:3d} n={m.sum():7d} price {price.mean()*1e4:7.1f} fund {fund.mean()*1e4:7.1f} tot {tot.mean()*1e4:7.1f}  hit {np.mean(tot>0):.2f} median {np.median(tot)*1e4:6.1f}")
    for nm, mk in (("settle-next", settle_next), ("not-settle-next", ~settle_next)):
        m = np.isfinite(sig) & np.isfinite(ret1) & mk
        print(f"   {nm}: n={m.sum()} 1h price component {(-sig[m]*ret1[m]).mean()*1e4:6.1f}bp")
    m = np.isfinite(sig) & np.isfinite(ret1)
    pc = (-sig[m]*ret1[m])*1e4; hh = hour[m]
    print("   price 1h by hour:", " ".join(f"{h}:{pc[hh==h].mean():.0f}" for h in range(24)))
