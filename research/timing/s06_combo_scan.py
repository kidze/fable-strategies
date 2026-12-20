import sys,time; sys.path.insert(0,"C:/fable-strategies/research/timing")
from lib import *
p=load(["close","valid","liq_rank","fund_charge"])
A=pd.read_parquet("research/timing/agg.parquet"); T=pd.read_parquet("research/timing/tgt.parquet"); RP=pd.read_parquet("research/timing/rpct.parquet")
R=Runner(p,T)
rows=[]
trend={t:(own_index(T,t)>own_index(T,t).rolling(50).mean()) for t in ["btc","eth","t10"]}
for a in RP.columns:
    w="2022H2" if a in ("oi_g30","oi_rel30","lsr_glob","lsr_top") else "2021"
    st={"2021":"2021-01-01","2022H2":"2022-07-01"}[w]
    for d in (1,-1):
        pr=RP[a] if d==1 else 1-RP[a]
        for q in (1/3,0.5):
            f=(pr>q)
            for t in ["btc","eth","t10"]:
                sig=(trend[t]&f).astype(float)
                r=R.run(sig,t,start=st)
                rows.append(dict(agg=a,dir=d,q=round(q,2),tgt=t,win=w,**summ(r,sig,st)))
S=pd.DataFrame(rows); S.to_csv("results/timing/s06_combo.csv",index=False)
B=pd.read_csv("results/timing/s04_bench.csv",index_col=0)
pd.set_option("display.width",250); pd.set_option("display.max_rows",300)
pv=S.pivot_table(index=["agg","dir","q","win"],columns="tgt",values="calmar")
b=pd.DataFrame({t:[B.loc[f"{t}_2021_sma50","calmar"]] for t in ["btc","eth","t10"]})
print("sma50 calmar 2021 window:",b.round(2).to_dict("records"), " 2022H2:",{t:round(B.loc[f"{t}_2022H2_sma50","calmar"],2) for t in ["btc","eth","t10"]})
pv["min"]=pv.min(axis=1); pv["mean"]=pv[["btc","eth","t10"]].mean(axis=1)
print(pv.sort_values("mean",ascending=False).head(25).round(2))
print(len(S),"runs")
