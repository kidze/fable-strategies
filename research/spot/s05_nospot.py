from lib import *
u100=U(100,spot=False); u50=U(50,spot=False)
ns=(~sp_ok)
for top,u in ((100,u100),(50,u50)):
    print("top",top,"avg n nospot per year:",{y:round((u&ns)[p.index.year==y].sum(1).mean(),1) for y in range(2021,2026)})
    for h in (1,7,30):
        fw=fwd_ret(c,h)
        a=fw.where(u&ns).mean(1); b=fw.where(u&~ns).mean(1); m=fw.where(u).mean(1)
        am=fw.where(u&ns).median(1); bm=fw.where(u&~ns).median(1)
        d=(a-b).loc["2021-01-01":"2025-12-19"]
        ok=(u&ns).sum(1)>=3
        d=d[ok.loc[d.index]]
        # daily-sampled non-overlapping h
        ds=d.iloc[::h]
        t=ds.mean()/ds.std()*np.sqrt(len(ds))
        dm=(am-bm).loc[d.index].iloc[::h]
        print(f" h{h}: mean(nospot-spot) per {h}d = {d.mean()*100:.3f}% t={t:.2f} (n={len(ds)}) ; median-diff {dm.mean()*100:.3f}% ; by year:",
              {y:round(g.mean()*100,3) for y,g in d.groupby(d.index.year)})
# book: short nospot / long spot (equal weight within group), market neutral, top100 universe
def ns_book(u,hold=7,gross=0.5):
    wl=(u&~ns).astype(float); ws=(u&ns).astype(float)
    wl=wl.div(wl.sum(1).replace(0,np.nan),axis=0)*gross; ws=ws.div(ws.sum(1).replace(0,np.nan),axis=0)*gross
    ok=(ws.sum(1)>0)&(wl.sum(1)>0)
    w=(wl-ws).where(ok,0.0).fillna(0.0)
    return w
rows=[]
for top in (100,50):
    u=U(top,spot=False)
    rows.append(score_book(ns_book(u),p,label=f"long spot / short nospot EW top{top}"))
    rows.append(score_book(-ns_book(u),p,label=f"REV long nospot / short spot top{top}"))
# flow book inside nospot coins vs spot coins (K scaled)
fc7=-(p.fund_cum.ffill().diff(7))
pl30=rm(pimb,30); pabn=pl30-rm(pimb,180,60)
for top,k in ((100,20),):
    for lab,cond in (("ALL",None),("SPOT only",sp_ok),("NOSPOT only",ns)):
        u=universe(p,top,30)
        if cond is not None: u=u&cond
        sc=combo([xrank(pl30,u),xrank(pabn,u),xrank(fc7,u)])
        kk=k if cond is None or lab=="SPOT only" else 6
        P=slots(sc,k=kk,min_n=min(30,2*kk+2)) if lab!="NOSPOT only" else slots(sc,k=kk,min_n=14)
        rows.append(score_book(tranche(P,7),p,label=f"FLOW lead on {lab} top{top} K{kk}"))
# nospot share of u100 by year and flow IC in nospot vs spot
show(rows)
