import sys,time; sys.path.insert(0,"C:/fable-strategies/research/timing")
from lib import *
p=load(["close","valid","liq_rank","fund_charge"])
A=pd.read_parquet("research/timing/agg.parquet"); T=pd.read_parquet("research/timing/tgt.parquet")
R=Runner(p,T)
t0=time.time()
RP=A.apply(rpct); RP.to_parquet("research/timing/rpct.parquet"); print("rpct",time.time()-t0)
rows=[]
windows={"2021":"2021-01-01","2022H2":"2022-07-01"}
def bench(t,start):
    ix=own_index(T,t); out={}
    out["bh"]=summ(R.run(pd.Series(1.0,index=ix.index),t,start=start))
    s=(ix>ix.rolling(50).mean()).astype(float)
    out["sma50"]=summ(R.run(s,t,start=start),s,start)
    return out
B={(t,w):bench(t,s) for t in ["btc","eth","t10"] for w,s in windows.items()}
pd.DataFrame({f"{k[0]}_{k[1]}_{n}":v for k,d in B.items() for n,v in d.items()}).T.to_csv("results/timing/s04_bench.csv")
for a in RP.columns:
    w = "2022H2" if (a.startswith(("oi_","lsr_","btc_oi","btc_lsr")) and a!="btc_oi_g30x") else "2021"
    # btc own positioning has data from 2020-10; market-wide positioning from 2022
    if a in ("btc_oi_g30","btc_oi_rel30","btc_lsr_glob","btc_lsr_top"): w="2021"
    for d in (1,-1):
        pr = RP[a] if d==1 else 1-RP[a]
        for q in (1/3,0.5,2/3):
            sig=(pr>q).astype(float).where(pr.notna(),0.0)
            for t in ["btc","eth","t10"]:
                r=R.run(sig,t,start=windows[w])
                rows.append(dict(agg=a,dir=d,q=round(q,2),tgt=t,win=w,**summ(r,sig,windows[w])))
S=pd.DataFrame(rows); S.to_csv("results/timing/s04_scan.csv",index=False)
print(len(S),"runs",time.time()-t0)
