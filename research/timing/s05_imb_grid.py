import sys,time; sys.path.insert(0,"C:/fable-strategies/research/timing")
from lib import *
p=load(["close","valid","liq_rank","fund_charge","qvol","tbq"])
T=pd.read_parquet("research/timing/tgt.parquet")
R=Runner(p,T)
q_=p.f["qvol"]["btc"]; t_=p.f["tbq"]["btc"]
imb1=2*t_/q_-1
print(imb1.groupby(imb1.index.year).agg(["mean","std","min","max"]).round(4))
print("daily imb autocorr", imb1.autocorr(1), imb1.autocorr(7), "corr(imb1, ret)", imb1.corr(T.btc))
rows=[]
for n in (5,10,15,20,30,45,60,90):
    imb=2*t_.rolling(n).sum()/q_.rolling(n).sum()-1
    for w in (180,365,730):
        pr=rpct(imb,w,min(180,w))
        for q in (0.5,0.6,0.67,0.75,0.85):
            sig=(pr>q).astype(float).where(pr.notna(),0.0)
            d=dict(n=n,w=w,q=q)
            for t in ("btc","eth","t10"):
                m=summ(R.run(sig,t),sig)
                d[f"{t}_cagr"]=m["cagr"]; d[f"{t}_mdd"]=m["mdd"]; d[f"{t}_cal"]=m["calmar"]; d[f"{t}_rt"]=m["rt"]
            rows.append(d)
G=pd.DataFrame(rows); G.to_csv("results/timing/s05_imb_grid.csv",index=False)
pd.set_option("display.width",250); pd.set_option("display.max_rows",300)
print(G.pivot_table(index=["w","n"],columns="q",values="btc_cal").round(2))
print(G.pivot_table(index=["w","n"],columns="q",values="eth_cal").round(2))
print(G.pivot_table(index=["w","n"],columns="q",values="t10_cal").round(2))
