import sys,time; sys.path.insert(0,"C:/fable-strategies/research/timing")
from lib import *
p=load(["close","valid","liq_rank","fund_charge","qvol","tbq","fund_cum"])
T=pd.read_parquet("research/timing/tgt.parquet")
R=Runner(p,T)
fc=p.f["fund_cum"]["btc"]
rows=[]
for ni in (30,45,60):
  prI=rpct(btc_imb(p,ni),365,180)
  for nf in (14,30,60):
    prF=rpct(fc.diff(nf),365,180)
    for q in (0.6,0.67,0.75):
        comp=(prI+prF)/2
        sig=(comp>q).astype(float).where(comp.notna(),0)
        d=dict(ni=ni,nf=nf,q=q,exp=round(sig.loc["2021":].mean(),2),rt=int((sig.loc["2021":].diff()==1).sum()))
        for t in ("btc","eth","t10"):
            m=summ(R.run(sig,t)); d[t]=f"{m['cagr']:.2f}/{m['mdd']:.2f}/{m['calmar']:.2f}"
        rows.append(d)
print(pd.DataFrame(rows).to_string())
# funding alone
rows=[]
for nf in (14,30,60):
    prF=rpct(fc.diff(nf),365,180)
    for q in (0.5,0.67,0.75):
        sig=(prF>q).astype(float).where(prF.notna(),0); d=dict(nf=nf,q=q)
        for t in ("btc","eth","t10"):
            m=summ(R.run(sig,t)); d[t]=f"{m['cagr']:.2f}/{m['mdd']:.2f}/{m['calmar']:.2f}"
        rows.append(d)
print("btc funding alone"); print(pd.DataFrame(rows).to_string())
