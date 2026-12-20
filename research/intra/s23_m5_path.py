from fundlib2 import *
from fable.data import load_m5
import warnings; warnings.filterwarnings("ignore")
cs = ever_top(50)
p = hp(["liq_rank","prem_avg","fund_last","fund_cum"], cs, start="2020-11-01")
nxt, settle2 = schedule_from_cum(p.fund_cum)
sig = predicted_rate2(p.prem_avg, settle2, p.fund_last)
valid = p.valid; age = valid.cumsum()
elig = (p.liq_rank<=50)&valid&(age>=720)
ev = (sig.abs()>=0.003)&elig&(nxt==2)&(p.index>="2021-01-01")[:,None]
pos = np.argwhere(ev.to_numpy())
print("events", len(pos))
coins_ev = pd.Series([p.coins[j] for _, j in pos]).value_counts()
print(coins_ev.head(15).to_dict(), "n coins", len(coins_ev))
top = list(coins_ev.index[:30])
m5 = load_m5(top, dev=True, fields=("open","high","low","close","volume","qvol","tbq","trades"))
c5 = m5.close
rows = []
for t, j in pos:
    cn = p.coins[j]
    if cn not in top: continue
    E = p.index[t] + pd.Timedelta("1h")           # entry time (close of row t)
    s = -np.sign(sig.iloc[t, j])
    offs = np.arange(-6, 49)                      # 5m steps from E
    tt = E + pd.to_timedelta(offs*5 - 5, unit="m")
    try:
        px = c5[cn].reindex(tt).to_numpy()
    except KeyError:
        continue
    p0 = c5[cn].get(E - pd.Timedelta("5min"), np.nan)
    if not np.isfinite(p0): continue
    rows.append(s*(px/p0-1)*1e4)
A = np.array(rows)
print("n paths", A.shape)
df = pd.DataFrame({"off_min": np.arange(-6,49)*5, "mean_bp": np.nanmean(A,0), "median_bp": np.nanmedian(A,0), "hit": np.nanmean(A>0,0)})
print(df.iloc[::1].round(1).to_string(index=False))
