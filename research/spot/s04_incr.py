from lib import *
import time; t0=time.time()
fc7=-(p.fund_cum.ffill().diff(7))
pl30=rm(pimb,30); pabn=pl30-rm(pimb,180,60)
s30=rm(simb,30); sabn=s30-rm(simb,180,60)
tot=2*(p.tbq+p.sp_tbq.fillna(0))/(p.qvol+p.sp_qvol.fillna(0))-1
tot30=rm(tot,30); tabn=tot30-rm(tot,180,60)
shc7=rm(sh,7)-rm(sh,90,30); shc30=rm(sh,30)-rm(sh,180,60)
pm7=-(rm(prem,7)*3-rm(fd,7)); pr1=-prem
E={ # extra rank features
 "simb30":lambda u:[xrank(s30,u)],
 "simb30+sabn":lambda u:[xrank(s30,u),xrank(sabn,u)],
 "shchg7":lambda u:[xrank(shc7,u)],
 "shchg30":lambda u:[xrank(shc30,u)],
 "-prem7mf":lambda u:[xrank(pm7,u)],
 "-prem1":lambda u:[xrank(pr1,u)],
 "netsp30":lambda u:[xrank(rm(netsp,30),u)],
}
rows=[];rets={}
for top,k in ((100,20),(50,10)):
    u=U(top)
    base=[xrank(pl30,u),xrank(pabn,u),xrank(fc7,u)]
    b=book(combo(base),u,k,label=f"FLOW top{top}")
    rows.append(b); rets[b['case']]=b['_res'].nav.pct_change()
    # replace perp flow with total flow
    b=book(combo([xrank(tot30,u),xrank(tabn,u),xrank(fc7,u)]),u,k,label=f"FLOW with spot+perp pooled imbalance top{top}")
    rows.append(b); rets[b['case']]=b['_res'].nav.pct_change()
    for n,f in E.items():
        ex=f(u)
        for w in (0.5,1.0):
            wts=[1,1,1]+[w/len(ex)]*len(ex)   # total extra weight w
            b=book(combo(base+ex,wts),u,k,label=f"FLOW + {w}*{n} top{top}")
            rows.append(b); rets[b['case']]=b['_res'].nav.pct_change()
    print(top,time.time()-t0,flush=True)
t=show(rows); t.to_csv("results/spot/s04_incr.csv",index=False)
R=pd.DataFrame(rets).loc["2021-01-02":]
for top in (100,50):
    cc=[c_ for c_ in R.columns if c_.endswith(f"top{top}")]
    print(R[cc].corr().iloc[0].round(3).to_string())
