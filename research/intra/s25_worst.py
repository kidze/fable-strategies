from fundlib2 import *
import warnings; warnings.filterwarnings("ignore")
cs = ever_top(50)
p = hp(["liq_rank","prem_avg","fund_last","fund_cum","fund_charge"], cs, start="2020-11-01")
nxt, settle2 = schedule_from_cum(p.fund_cum)
sig = predicted_rate2(p.prem_avg, settle2, p.fund_last)
valid = p.valid; age = valid.cumsum()
elig = (p.liq_rank<=50)&valid&(age>=720)
close = p.close.to_numpy(); fc = p.f["fund_charge"].to_numpy()
for THR in (0.003,):
    ev = (sig.abs()>=THR)&elig&(nxt==2)&(p.index>="2021-01-01")[:,None]
    pos = np.argwhere(ev.to_numpy())
    rec = []
    for t, j in pos:
        s = -np.sign(sig.iloc[t,j])
        base = s*(close[t+2,j]/close[t,j]-1) - s*(fc[t+1,j]+fc[t+2,j])
        late = s*(close[t+3,j]/close[t+1,j]-1) - s*(fc[t+2,j]+fc[t+3,j]) if t+3 < len(close) else np.nan
        rec.append((p.index[t], p.coins[j], s, sig.iloc[t,j], base*1e4, late*1e4, p.liq_rank.iloc[t,j]))
    R = pd.DataFrame(rec, columns=["t","coin","side","sig","base_bp","late_bp","rank"])
    print("n", len(R), "base mean", R.base_bp.mean(), "late mean", R.late_bp.mean())
    print(R.sort_values("late_bp").head(12).round(1).to_string(index=False))
    print(R.sort_values("base_bp").head(8).round(1).to_string(index=False))
    R["yr"] = R.t.dt.year
    print(R.groupby("yr")[["base_bp","late_bp"]].agg(["mean","median","count"]).round(1))
    print("late mean excluding worst 10:", R.sort_values("late_bp").iloc[10:].late_bp.mean(), " base excl worst 10:", R.sort_values("base_bp").iloc[10:].base_bp.mean())
    print("by side:"); print(R.groupby("side")[["base_bp","late_bp"]].agg(["mean","median","count"]).round(1))
    print("by rank bucket:"); R["rb"] = pd.cut(R["rank"], [0,10,20,30,50]); print(R.groupby("rb")[["base_bp","late_bp"]].agg(["mean","count"]).round(1))
