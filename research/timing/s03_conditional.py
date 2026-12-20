import sys; sys.path.insert(0,"C:/fable-strategies/research/timing")
from lib import *
import statsmodels.api as sm
A=pd.read_parquet("research/timing/agg.parquet"); T=pd.read_parquet("research/timing/tgt.parquet"); P=pd.read_parquet("research/timing/pct.parquet")
START="2021-01-01"
up=(A.btc_ma50>0).astype(float)
rows=[]
for a in P.columns:
    if a in ("btc_ma50",): continue
    for t in ["btc","eth","t10"]:
        for h in [7,14,30]:
            y=fwd(T[t],h)
            d=pd.DataFrame({"pr":P[a],"up":up,"y":y}).loc[START:].dropna()
            if len(d)<300: continue
            X=sm.add_constant(pd.DataFrame({"up":d.up,"pc":d.pr-0.5}))
            m=sm.OLS(d.y,X).fit(cov_type="HAC",cov_kwds={"maxlags":h+2})
            # within-trend tercile spreads
            out={}
            for nm,g in d.groupby("up"):
                hi=g.y[g.pr>2/3].mean(); lo=g.y[g.pr<1/3].mean(); out[nm]=hi-lo
            rows.append(dict(agg=a,tgt=t,h=h,n=len(d),b_pc=m.params["pc"],t_pc=m.tvalues["pc"],t_up=m.tvalues["up"],sp_down=out.get(0.0),sp_up=out.get(1.0)))
R=pd.DataFrame(rows); R.to_csv("results/timing/s03_conditional.csv",index=False)
pd.set_option("display.width",250); pd.set_option("display.max_rows",300)
for h in [7,30]:
    print("h",h); print(R[R.h==h].pivot(index="agg",columns="tgt",values="t_pc").round(1))
print("corr of percentile with btc_ma50 pct:")
print(P.corrwith(P["btc_ma50"]).round(2).sort_values().to_string())
