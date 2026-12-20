from lib import *
from fable.research import _rank_rows
# Fama-MacBeth on centred ranks, forward h-day return (rank), universe top N with spot
def cs_ranks(f,u):
    return xrank(f,u)
fc7=-(p.fund_cum.ffill().diff(7))
F={
 "pimb30":rm(pimb,30),"pabn":rm(pimb,30)-rm(pimb,180,60),
 "simb30":rm(simb,30),"sabn":rm(simb,30)-rm(simb,180,60),
 "fc7":fc7,
 "tot30":rm(2*(p.tbq+p.sp_tbq.fillna(0))/(p.qvol+p.sp_qvol.fillna(0))-1,30),
 "sh7chg":rm(sh,7)-rm(sh,90,30),
 "-prem7mf":-(rm(prem,7)*3-rm(fd,7)),
 "-prem1":-prem,
 "-gap7":-rm(gap,7),
}
def fm(names,top,h,fwdr=None):
    u=U(top)
    R=[cs_ranks(F[n],u).to_numpy() for n in names]
    y=xrank(fwd_ret(c,h),u).to_numpy()
    T=len(y); co=[]
    idx=p.index
    for t in range(T):
        m=np.isfinite(y[t])
        for r in R: m&=np.isfinite(r[t])
        if m.sum()<25: co.append(np.full(len(names)+1,np.nan)); continue
        X=np.column_stack([np.ones(m.sum())]+[r[t][m] for r in R])
        b=np.linalg.lstsq(X,y[t][m],rcond=None)[0]; co.append(b)
    co=pd.DataFrame(co,index=idx,columns=["a"]+names).loc["2021-01-01":"2025-12-19"].dropna()
    m=co.mean(); t=m/co.std()*np.sqrt(len(co)/h)
    return pd.DataFrame({"coef":m,"t":t})
for top in (100,50):
  for h in (7,30):
    for names in (["pimb30","pabn","fc7"],["pimb30","pabn","fc7","simb30","sabn"],["pimb30","simb30"],["pimb30","pabn","fc7","sh7chg"],["pimb30","pabn","fc7","-prem7mf","-prem1"],["pimb30","pabn","fc7","-gap7"],["tot30","pabn","fc7"]):
        r=fm(names,top,h)
        print(f"top{top} h{h}", " | ".join(f"{n}:{r.loc[n,'coef']*100:.2f}({r.loc[n,'t']:.1f})" for n in names),flush=True)
