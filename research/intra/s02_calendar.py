from common import *
cs = ever_top(30)
p = hp(["liq_rank","fund_charge","qvol"], cs, start="2020-12-31")
close = p.close
r = close.pct_change(fill_method=None) * 1e4   # bps
r = r.where(p.valid)
u = (p.liq_rank <= 30)
maj = [c for c in ["btc","eth","sol","bnb","xrp","doge"] if c in r.columns]
ew = r.where(u).mean(axis=1)
ewm = r[maj].mean(axis=1)
ewr = r.where(u).drop(columns=maj).mean(axis=1)
R = pd.DataFrame({"ew30": ew, "majors": ewm, "rest": ewr, "btc": r["btc"]}).loc["2021-01-01":"2025-12-19"]
print(R.describe().T[["mean","std"]])
def tab(R, key, name):
    g = R.groupby(key)
    out = {}
    for c in R.columns:
        m = g[c].mean(); s = g[c].std(); n = g[c].count()
        out[c+"_m"] = m; out[c+"_t"] = m/(s/np.sqrt(n))
    return pd.DataFrame(out)
h = R.index.hour
print("== hour-of-day (bar open hour), mean bps/hour and t")
T = tab(R, h, "hour")
print(T.round(2))
print("== per year ew30 hour means (bps)")
Y = R["ew30"].groupby([R.index.year, h]).mean().unstack(0)
print(Y.round(1))
# stability: correlation across years of hour profile
print(Y.corr().round(2))
print("== day of week (0=Mon)")
print(tab(R, R.index.dayofweek, "dow").round(2))
Yd = R["ew30"].groupby([R.index.year, R.index.dayofweek]).sum().unstack(0)/ (R.groupby([R.index.year, R.index.dayofweek]).size().unstack(0)/24)
print("per-year day-of-week mean bps/day"); print(Yd.round(1))
Yb = R["btc"].groupby([R.index.year, R.index.dayofweek]).sum().unstack(0)/ (R.groupby([R.index.year, R.index.dayofweek]).size().unstack(0)/24)
print("btc"); print(Yb.round(1))
