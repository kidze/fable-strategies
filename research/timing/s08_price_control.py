import sys,time; sys.path.insert(0,"C:/fable-strategies/research/timing")
from lib import *
p=load(["close","valid","liq_rank","fund_charge","qvol","tbq"])
T=pd.read_parquet("research/timing/tgt.parquet")
R=Runner(p,T)
ix={t:own_index(T,t) for t in ("btc","eth","t10")}
rows=[]
for n in (10,20,30,45,60,90):
  for w in (180,365):
    for q in (0.5,0.6,0.67,0.75,0.85):
        d=dict(n=n,w=w,q=q)
        for t in ("btc","eth","t10"):
            pr=rpct(ix[t].pct_change(n),w,min(180,w))
            sig=(pr>q).astype(float).where(pr.notna(),0.0)
            m=summ(R.run(sig,t),sig); d[f"{t}_cagr"]=m["cagr"];d[f"{t}_cal"]=m["calmar"]; d[f"{t}_mdd"]=m["mdd"]
        rows.append(d)
G=pd.DataFrame(rows); G.to_csv("results/timing/s08_price_mom_control.csv",index=False)
pd.set_option("display.width",250); pd.set_option("display.max_rows",300)
print("PRICE momentum percentile control: BTC calmar"); print(G.pivot_table(index=["w","n"],columns="q",values="btc_cal").round(2))
print("ETH calmar"); print(G.pivot_table(index=["w","n"],columns="q",values="eth_cal").round(2))
print("BTC cagr w365"); print(G[G.w==365].pivot_table(index="n",columns="q",values="btc_cagr").round(2))
# exposure overlap with imb rule
sig_i=sig_imb(p,45,365,0.75); pr=rpct(ix["btc"].pct_change(45),365,180); sig_m=(pr>0.75).astype(float)
x=pd.DataFrame({"i":sig_i,"m":sig_m}).loc["2021":]
print("corr imb vs mom45 exposure",x.corr().iloc[0,1],"overlap share of imb-days that are mom-days",(x.i*x.m).sum()/x.i.sum())
