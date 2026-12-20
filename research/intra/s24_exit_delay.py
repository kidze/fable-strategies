from fundlib2 import *
from fable.data import load_m5
import warnings; warnings.filterwarnings("ignore")
cs = ever_top(50)
p = hp(["liq_rank","prem_avg","fund_last","fund_cum","fund_charge"], cs, start="2020-11-01")
nxt, settle2 = schedule_from_cum(p.fund_cum)
sig = predicted_rate2(p.prem_avg, settle2, p.fund_last)
valid = p.valid; age = valid.cumsum()
elig = (p.liq_rank<=50)&valid&(age>=720)
fcv = p.f["fund_charge"].to_numpy()
for THR in (0.002, 0.003):
    ev = (sig.abs()>=THR)&elig&(nxt==2)&(p.index>="2021-01-01")[:,None]
    pos = np.argwhere(ev.to_numpy())
    coins_ev = pd.Series([p.coins[j] for _, j in pos]).value_counts()
    top = list(coins_ev.index[:40])
    m5 = load_m5(top, dev=True, fields=("open","high","low","close","volume","qvol","tbq","trades"))
    c5 = m5.close
    offs = np.array([-15,-10,-5,0,5,10,15,30,60])
    rows = []; fnd = []; yrs=[]
    for t, j in pos:
        cn = p.coins[j]
        if cn not in top: continue
        E = p.index[t] + pd.Timedelta("1h")
        s = -np.sign(sig.iloc[t, j])
        p0 = c5[cn].get(E - pd.Timedelta("5min"), np.nan)
        if not np.isfinite(p0): continue
        # entry offsets (late fill) and exit offsets
        S = E + pd.Timedelta("2h")
        px_exit = np.array([c5[cn].get(S + pd.Timedelta(minutes=int(o)) - pd.Timedelta("5min"), np.nan) for o in offs])
        px_ent = np.array([c5[cn].get(E + pd.Timedelta(minutes=int(o)) - pd.Timedelta("5min"), np.nan) for o in (0,5,10,15,30)])
        f = s*(-1)*fcv[t+2, j]*(-1)  # funding gain = -position * rate... position s: pays s*rate
        gain_f = -s*fcv[t+2, j]
        rows.append(np.concatenate([s*(px_exit/p0-1)*1e4, s*(px_exit/px_ent[3]-1)*1e4, s*(px_exit[3]/px_ent-1)*1e4])); fnd.append(gain_f*1e4); yrs.append(p.index[t].year)
    A = np.array(rows); F = np.array(fnd); Y = np.array(yrs)
    print(f"=== thr {THR}: n={len(A)} (top-40 event coins), mean funding {np.nanmean(F):.1f}bp")
    print("exit delay (min after settlement) : price | price+fund | net(-20bp) | by year net")
    for i, o in enumerate(offs):
        pr = A[:, i]; tot = pr + F - 20
        by = " ".join(f"{np.nanmean(tot[Y==y]):6.1f}" for y in range(2021,2026) if (Y==y).sum()>5)
        print(f"  exit S{o:+4d}m: price {np.nanmean(pr):6.1f}  gross {np.nanmean(pr+F):6.1f}  net {np.nanmean(tot):6.1f}  hit {np.nanmean(tot>0):.2f} | {by}")
    print("entry delay (min after E), exit at S+0:")
    base = len(offs)*2
    for i, o in enumerate((0,5,10,15,30)):
        pr = A[:, base+i]; tot = pr + F - 20
        print(f"  entry E+{o:2d}m: price {np.nanmean(pr):6.1f} net {np.nanmean(tot):6.1f}")
