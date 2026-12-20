from common import *
import warnings; warnings.filterwarnings("ignore")
cs = ever_top(30)
p = hp(["liq_rank"], cs, start="2020-12-31")
r = (p.close.pct_change(fill_method=None) * 1e4).where(p.valid)
u = (p.liq_rank <= 30)
maj = [c for c in ["btc","eth","sol","bnb","xrp","doge"] if c in r.columns]
R = pd.DataFrame({"ew30": r.where(u).mean(axis=1), "btc": r["btc"], "majors": r[maj].mean(axis=1)}).loc["2021-01-01":"2025-12-19"]
h = R.index.hour
def win(name, mask, col="ew30"):
    # sum of returns over the masked hours, per day-instance: group consecutive
    x = R[col].where(mask)
    # per-year mean per active bar and t
    s = x.dropna()
    out = {"all_m": s.mean(), "n": len(s)}
    for y, g in s.groupby(s.index.year):
        out[str(y)] = g.mean()
    return name, out
rows = []
def hrs(*a): return np.isin(h, a)
cases = {
 "post-settle +0..+1 of 0/8/16 (bars 0,1,8,9,16,17)": hrs(0,1,8,9,16,17),
 "pre-settle -2..-1 (bars 22,23,6,7,14,15)": hrs(22,23,6,7,14,15),
 "settle-bar only (23,7,15)": hrs(23,7,15),
 "bar after settle (0,8,16)": hrs(0,8,16),
 "21-22 UTC": hrs(21,22),
 "04-05 UTC": hrs(4,5),
 "US open 13-15": hrs(13,14,15),
 "Asia 0-7": hrs(0,1,2,3,4,5,6,7),
 "EU 7-12": hrs(7,8,9,10,11),
 "US 13-20": hrs(13,14,15,16,17,18,19,20),
}
dow = R.index.dayofweek
cases["weekend Sat-Sun (bars)"] = np.isin(dow, [5,6])
cases["weekday"] = ~np.isin(dow, [5,6])
cases["Mon"] = dow==0
cases["Fri"] = dow==4
dom = R.index.day
cases["first 3 days of month"] = dom<=3
cases["last 3 days of month"] = dom>=28
cases["Mon 0-8 UTC"] = (dow==0)&(h<8)
cases["Sun 20-24"] = (dow==6)&(h>=20)
for col in ("ew30","btc"):
    print("=====", col)
    T = pd.DataFrame({n: win(n, m, col)[1] for n, m in cases.items()}).T
    print(T.round(2))
# Gross edge scale: sum over a 2-hour window ~ 2x
