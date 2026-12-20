from common import *
import warnings; warnings.filterwarnings("ignore")
cs = ever_top(50)
p = hp(["liq_rank","fund_charge","fund_last","prem_avg"], cs, start="2020-12-01")
close = p.close; fc = p.f["fund_charge"].fillna(0); fl = p.fund_last
uni = (p.liq_rank <= 50) & p.valid
nxt = fc.shift(-1); ret1 = close.shift(-1)/close-1
thr=0.002
m = uni & (nxt != 0) & (fl.abs() >= thr) & ret1.notna()
s = np.sign(fl)[m].stack() if False else None
a = np.sign(fl.to_numpy())[m.to_numpy()]; r = ret1.to_numpy()[m.to_numpy()]; f = nxt.to_numpy()[m.to_numpy()]
print("n", m.sum().sum(), "price", (-a*r).mean()*1e4, "fund", (a*f).mean()*1e4)
# by sign
for sg in (1,-1):
    k = a==sg
    print(sg, k.sum(), "price", (-a[k]*r[k]).mean()*1e4, "fund", (a[k]*f[k]).mean()*1e4, "median ret", np.median(r[k])*1e4)
# check sign agreement between fl and actual next rate
print("sign agree", np.mean(np.sign(f)==a))
# same with prem_avg available
m2 = m & p.prem_avg.notna()
a = np.sign(fl.to_numpy())[m2.to_numpy()]; r = ret1.to_numpy()[m2.to_numpy()]
print("with prem_avg", m2.sum().sum(), (-a*r).mean()*1e4)
m3 = m & p.prem_avg.isna()
a = np.sign(fl.to_numpy())[m3.to_numpy()]; r = ret1.to_numpy()[m3.to_numpy()]
print("without prem_avg", m3.sum().sum(), (-a*r).mean()*1e4)
