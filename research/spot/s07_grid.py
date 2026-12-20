from lib import *
import time; t0=time.time()
fc7=-(p.fund_cum.ffill().diff(7))
pl30=rm(pimb,30); pabn=pl30-rm(pimb,180,60)
def build(top,k,w=1.0,hold=7,sw=30,spotonly=True,base=180,extra="pair"):
    u=U(top,spot=spotonly)
    ex=rm(simb,sw); exa=ex-rm(simb,base,base//3)
    R=[xrank(pl30,u),xrank(pabn,u),xrank(fc7,u)]
    wts=[1,1,1]
    if w>0:
        if extra=="pair": R+=[xrank(ex,u),xrank(exa,u)]; wts+=[w/2,w/2]
        elif extra=="lvl": R+=[xrank(ex,u)]; wts+=[w]
        elif extra=="abn": R+=[xrank(exa,u)]; wts+=[w]
    sc=combo(R,wts,need_all=spotonly)
    return tranche(slots(sc,k=k,min_n=min(30,2*k+2)),hold)
rows=[]
def go(label,top,k,**kw):
    f=kw.pop("score_kw",{})
    rows.append(score_book(build(top,k,**kw),p,label=label,**f))
# weight grid
for top,k in ((100,20),(50,10)):
    for w in (0,0.5,1,1.5,2,3):
        go(f"top{top} K{k} w={w}",top,k,w=w)
    for extra in ("lvl","abn"):
        go(f"top{top} K{k} w=1 {extra}",top,k,w=1,extra=extra)
    for sw in (14,21,45,60):
        go(f"top{top} K{k} w=1 simb win {sw}",top,k,w=1,sw=sw)
    for hold in (3,5,10,14):
        go(f"top{top} K{k} w=1 hold {hold}",top,k,w=1,hold=hold)
    for kk in ((10,15,25,30) if top==100 else (6,8,12,15)):
        go(f"top{top} K{kk} w=1",top,kk,w=1)
    go(f"top{top} K{k} w=1 full-universe (spot optional)",top,k,w=1,spotonly=False)
    go(f"top{top} K{k} w=0 full-universe (lead)",top,k,w=0,spotonly=False)
    print(top,time.time()-t0,flush=True)
t=show(rows); t.to_csv("results/spot/s07_grid.csv",index=False)
