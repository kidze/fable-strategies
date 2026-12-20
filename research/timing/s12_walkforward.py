import sys,time; sys.path.insert(0,"C:/fable-strategies/research/timing")
from lib import *
p=load(["close","valid","liq_rank","fund_charge","qvol","tbq"])
T=pd.read_parquet("research/timing/tgt.parquet")
q_=p.f["qvol"]["btc"]; t_=p.f["tbq"]["btc"]
rules={};
for n in (5,10,15,20,30,45,60,90):
    imb=2*t_.rolling(n).sum()/q_.rolling(n).sum()-1
    for w in (180,365):
        pr=rpct(imb,w,min(180,w))
        for q in (0.5,0.6,0.67,0.75,0.85):
            rules[(n,w,q)]=((pr>q)&pr.notna()).astype(float)
def pnl(sig,r): 
    pos=sig.shift(1).fillna(0); return pos*r - 0.001*sig.diff().abs().fillna(0).shift(0)
def stat(x):
    eq=(1+x).cumprod(); dd=(eq/eq.cummax()-1).min(); yrs=len(x)/365.25
    return (eq.iloc[-1]**(1/yrs)-1)/max(-dd,1e-3)
out={}
for t in ("btc","eth","t10"):
    r=T[t].fillna(0)
    P={k:pnl(s,r) for k,s in rules.items()}
    pieces=[];picks=[]
    for y in (2022,2023,2024,2025):
        tr=slice("2021-01-01",f"{y-1}-12-31"); te=slice(f"{y}-01-01",f"{y}-12-31")
        best=max(P,key=lambda k:stat(P[k].loc[tr])); picks.append((y,best))
        pieces.append(P[best].loc[te])
    wf=pd.concat(pieces)
    eq=(1+wf).cumprod(); yrs=len(wf)/365.25
    bh=r.loc["2022":"2025-12-19"]; bhe=(1+bh).cumprod()
    sma=(own_index(T,t)>own_index(T,t).rolling(50).mean()).astype(float).shift(1)*r
    sm=sma.loc["2022":"2025-12-19"]; sme=(1+sm).cumprod()
    f=lambda e,x:(round(e.iloc[-1]**(365.25/len(x))-1,3),round((e/e.cummax()-1).min(),3),round(x.mean()/x.std()*np.sqrt(365.25),2))
    print(t,"walk-forward 2022-25 (cagr,mdd,sharpe, proxy no funding):",f(eq,wf),"| bh",f(bhe,bh),"| sma50",f(sme,sm)); print("   picks",picks)
