import sys,time; sys.path.insert(0,"C:/fable-strategies/research/timing")
from lib import *
p=load(["close","valid","liq_rank","fund_charge","qvol","tbq"])
A=pd.read_parquet("research/timing/agg.parquet"); T=pd.read_parquet("research/timing/tgt.parquet"); RP=pd.read_parquet("research/timing/rpct.parquet")
R=Runner(p,T)
pd.set_option("display.width",250); pd.set_option("display.max_rows",300)
imb45=btc_imb(p,45); pr45=rpct(imb45,365,180); imb30=btc_imb(p,30); pr30=rpct(imb30,365,180)
def row(name,sig,rb="1D"):
    d={"name":name,"rt":int((sig.loc["2021":]>0).astype(int).diff().clip(lower=0).sum()),"exp":round(sig.loc["2021":].abs().mean(),2)}
    for t in ("btc","eth","t10"):
        m=summ(R.run(sig,t))
        d[t]=f"{m['cagr']:.2f}/{m['mdd']:.2f}/{m['calmar']:.2f}"
        d[t+"_sh"]=round(m["sharpe"],2)
    return d
rows=[]
b=(pr45>0.75).astype(float).where(pr45.notna(),0)
rows.append(row("long/flat n45 q.75",b))
for lo in (0.1,0.25,0.4):
    s=b.copy(); s[(pr45<lo)]=-1.0; rows.append(row(f"long/short short<{lo}",s))
# soft exposure
for a,bb in ((0.5,0.9),(0.6,0.9),(0.5,1.0),(0.67,0.95)):
    s=((pr45-a)/(bb-a)).clip(0,1).where(pr45.notna(),0); rows.append(row(f"soft ramp {a}-{bb}",s))
# hysteresis in/out
def hyst(pr,qin,qout):
    out=np.zeros(len(pr)); st=0
    for i,x in enumerate(pr.to_numpy()):
        if x==x:
            if st==0 and x>qin: st=1
            elif st==1 and x<qout: st=0
        out[i]=st
    return pd.Series(out,index=pr.index)
for qin,qout in ((0.75,0.5),(0.75,0.6),(0.85,0.6),(0.67,0.5)):
    rows.append(row(f"hysteresis in{qin} out{qout}",hyst(pr45,qin,qout)))
# composites with trend / other aggs
trend=lambda t:(own_index(T,t)>own_index(T,t).rolling(50).mean())
btcT=trend("btc").astype(float)
rows.append(row("imb45>.75 AND btc sma50",b*btcT))
rows.append(row("imb45>.75 OR btc sma50 & imb>.5",((pr45>0.75)|((btcT>0)&(pr45>0.5))).astype(float)))
comp=(RP["btc_imb30"]+RP["btc_fund30"])/2
rows.append(row("mean pct(btc_imb30,btc_fund30)>.67",(comp>0.67).astype(float).where(comp.notna(),0)))
comp=(RP["btc_imb30"]+(1-RP["btc_lsr_glob"]))/2
rows.append(row("mean pct(btc_imb30, 1-btc_lsr_glob)>.67",(comp>0.67).astype(float).where(comp.notna(),0)))
comp=(RP["btc_imb30"]+RP["imb30"])/2
rows.append(row("mean pct(btc_imb30, mkt imb30)>.67",(comp>0.67).astype(float).where(comp.notna(),0)))
comp=(RP["btc_imb30"]+RP["br50"])/2
rows.append(row("mean pct(btc_imb30, breadth50)>.67",(comp>0.67).astype(float).where(comp.notna(),0)))
V=pd.DataFrame(rows); print(V.to_string()); V.to_csv("results/timing/s11_variants.csv",index=False)
