import sys; sys.path.insert(0,"C:/fable-strategies/research/timing")
from lib import *
import statsmodels.api as sm
A=pd.read_parquet("research/timing/agg.parquet"); T=pd.read_parquet("research/timing/tgt.parquet")
START="2021-01-01"
def pct(x, minp=180):
    return x.expanding(min_periods=minp).apply(lambda a:(a<=a[-1]).mean(), raw=True)
P=A.apply(pct)
P.to_parquet("research/timing/pct.parquet")
rows=[]
H=[1,3,7,14,30]
F={(t,h):fwd(T[t],h) for t in ["btc","eth","t10"] for h in H}
for a in P.columns:
    pr=P[a]
    for t in ["btc","eth","t10"]:
        for h in H:
            y=F[(t,h)]
            d=pd.DataFrame({"pr":pr,"y":y}).loc[START:].dropna()
            if len(d)<300: continue
            hi=(d.pr>2/3).astype(float); lo=(d.pr<1/3).astype(float)
            X=sm.add_constant(pd.DataFrame({"hi":hi,"lo":lo}))
            m=sm.OLS(d.y,X).fit(cov_type="HAC",cov_kwds={"maxlags":h+2})
            con=m.t_test("hi - lo = 0")
            q=pd.cut(d.pr,[0,.2,.4,.6,.8,1.0],labels=False,include_lowest=True)
            qm=d.y.groupby(q).mean()
            yr={}
            for yy,g in d.groupby(d.index.year):
                gh=g.y[g.pr>2/3].mean(); gl=g.y[g.pr<1/3].mean()
                yr[yy]=gh-gl
            rows.append(dict(agg=a,tgt=t,h=h,n=len(d),lo=d.y[lo>0].mean(),mid=d.y[(lo==0)&(hi==0)].mean(),hi=d.y[hi>0].mean(),
                 spread=float(con.effect[0]),t=float(con.tvalue[0][0]),q1=qm.get(0),q5=qm.get(4),
                 ypos=sum(v>0 for v in yr.values()),yneg=sum(v<0 for v in yr.values()),
                 **{f"y{k%100}":v for k,v in yr.items()}))
R=pd.DataFrame(rows); R.to_csv("results/timing/s02_buckets.csv",index=False)
print(len(R),"tests")
