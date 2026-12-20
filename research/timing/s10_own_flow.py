import sys,time; sys.path.insert(0,"C:/fable-strategies/research/timing")
from lib import *
import statsmodels.api as sm
p=load(["close","valid","liq_rank","qvol","tbq"])
c=p.f["close"]; v=p.f["valid"]; lr=p.f["liq_rank"]
U=(lr<=100)&v&(v.cumsum()>=400)
n=45
imb=2*p.f["tbq"].rolling(n).sum()/p.f["qvol"].rolling(n).sum().replace(0,np.nan)-1
# rolling-365 percentile per coin (vectorised with rank over window via pandas rolling rank)
pr=imb.rolling(365,min_periods=180).rank(pct=True)
flag=(pr>0.75)
btcflag=flag["btc"]
for h in (7,14,30):
    f=c.shift(-h)/c-1
    f=f.clip(upper=3)   # tame squeezes
    m=U&pr.notna()&f.notna()
    a=f.where(m&flag).mean(axis=1); b=f.where(m&~flag).mean(axis=1)
    d=(a-b).loc["2021":].dropna()
    X=sm.add_constant(pd.Series(1.0,index=d.index)).iloc[:,[0]]
    mm=sm.OLS(d,X).fit(cov_type="HAC",cov_kwds={"maxlags":h+2})
    byy=d.groupby(d.index.year).mean().round(4).to_dict()
    print(f"own-flow flagged minus unflagged coins, top100, h={h}: mean {d.mean():.4f} t={mm.tvalues.iloc[0]:.2f} by year {byy}")
    # does the btc flag matter for alts: alt return when btc flagged vs not (equal-weight top100)
    ew=f.where(m).mean(axis=1)
    e=pd.DataFrame({"ew":ew,"bf":btcflag}).loc["2021":].dropna()
    X=sm.add_constant(e.bf.astype(float)); mm=sm.OLS(e.ew,X).fit(cov_type="HAC",cov_kwds={"maxlags":h+2})
    print(f"   EW top100 fwd {h}d | BTC-flow flag: on {e.ew[e.bf].mean():.4f} off {e.ew[~e.bf].mean():.4f} t={mm.tvalues.iloc[1]:.2f}")
