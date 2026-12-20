import sys,time; sys.path.insert(0,"C:/fable-strategies/research/timing")
from lib import *
p=load(["close","valid","liq_rank","fund_charge","qvol","tbq"])
A=pd.read_parquet("research/timing/agg.parquet"); T=pd.read_parquet("research/timing/tgt.parquet"); RP=pd.read_parquet("research/timing/rpct.parquet")
idx=T.index; N=len(idx); i0=idx.get_loc(pd.Timestamp("2021-01-01",tz="UTC")); i1=N-1
rets={t:T[t].fillna(0.0).to_numpy() for t in ("btc","eth","t10")}
STAT='sharpe'
def calmar_many(pos, r, shift):
    """pos: [rules, N] exposures decided at close of row i (0/1). r daily returns rolled by shift. window i0..i1"""
    rr=np.roll(r,shift)
    ps=pos[:,i0-1:i1]            # decisions at rows i0-1..i1-1
    rn=rr[i0:i1+1]
    dp=np.abs(np.diff(np.concatenate([np.zeros((pos.shape[0],1)),ps],axis=1),axis=1))[:,:ps.shape[1]]
    pnl=ps*rn[None,:]-0.001*dp
    eq=np.cumprod(1+pnl,axis=1)
    peak=np.maximum.accumulate(eq,axis=1)
    mdd=(eq/peak-1).min(axis=1)
    yrs=(len(rn))/365.25
    cagr=eq[:,-1]**(1/yrs)-1
    if STAT=='sharpe':
        return pnl.mean(axis=1)/np.maximum(pnl.std(axis=1),1e-9)*np.sqrt(365.25)
    return cagr/np.maximum(-mdd,1e-3)
# set1: imb family on BTC
q_=p.f["qvol"]["btc"]; t_=p.f["tbq"]["btc"]
pos1=[];names1=[]
for n in (5,10,15,20,30,45,60,90):
    imb=2*t_.rolling(n).sum()/q_.rolling(n).sum()-1
    for w in (180,365,730):
        pr=rpct(imb,w,min(180,w))
        for q in (0.5,0.6,0.67,0.75,0.85):
            pos1.append(((pr>q)&pr.notna()).astype(float).to_numpy()); names1.append((n,w,q))
pos1=np.array(pos1)
act=calmar_many(pos1,rets["btc"],0)
print("set1 actual max proxy calmar",act.max(),names1[act.argmax()],"median",np.median(act))
rng=np.random.default_rng(1)
ks=rng.integers(120,N-120,size=300)
nullmax=np.array([calmar_many(pos1,rets["btc"],k).max() for k in ks])
nullmed=np.array([np.median(calmar_many(pos1,rets["btc"],k)) for k in ks])
print("set1 null max: mean %.2f  p95 %.2f  p99 %.2f ; P(null max >= actual max) = %.3f"%(nullmax.mean(),np.quantile(nullmax,.95),np.quantile(nullmax,.99),(nullmax>=act.max()).mean()))
print("set1 null median-of-grid: p95 %.2f; actual median %.2f; P(null med>=act med)=%.3f"%(np.quantile(nullmed,.95),np.median(act),(nullmed>=np.median(act)).mean()))
# set2: broad scan, mean calmar over btc/eth/t10
cols=[c for c in RP.columns if not c.startswith(("oi_","lsr_","btc_oi","btc_lsr"))]
pos2=[];names2=[]
for a in cols:
    for d in (1,-1):
        pr=RP[a] if d==1 else 1-RP[a]
        for q in (1/3,.5,2/3):
            pos2.append(((pr>q)&pr.notna()).astype(float).to_numpy()); names2.append((a,d,round(q,2)))
pos2=np.array(pos2)
def mean3(k): return np.mean([calmar_many(pos2,rets[t],k) for t in ("btc","eth","t10")],axis=0)
act2=mean3(0); print("set2 actual max mean-calmar",act2.max(),names2[act2.argmax()], "n rules",len(names2))
null2=np.array([mean3(k).max() for k in ks[:200]])
print("set2 null max: mean %.2f p95 %.2f p99 %.2f ; P(null>=actual)=%.3f"%(null2.mean(),np.quantile(null2,.95),np.quantile(null2,.99),(null2>=act2.max()).mean()))
top=np.argsort(-act2)[:8]; print([(names2[i],round(act2[i],2)) for i in top])
