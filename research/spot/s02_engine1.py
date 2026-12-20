from lib import *
import time
t0=time.time()
def R(x,u): return xrank(x,u)
fc7=-(p.fund_cum.ffill().diff(7))
simb30=rm(simb,30); simb60=rm(simb,60); simb14=rm(simb,14)
pl30=rm(pimb,30); pabn=pl30-rm(pimb,180,60)
rows=[]
def run(name,fn,top,k,hold=7,spot=True):
    u=U(top,spot)
    s=fn(u)
    rows.append(book(s,u,k,hold,label=f"{name} top{top} K{k} h{hold}"))
cfg=[(100,20),(50,10)]
S={
 "FLOW(lead)":lambda u: combo([R(pl30,u),R(pabn,u),R(fc7,u)]),
 "perp30 only":lambda u: R(pl30,u),
 "simb30":lambda u: R(simb30,u),
 "simb60":lambda u: R(simb60,u),
 "simb14":lambda u: R(simb14,u),
 "simb30+abn":lambda u: combo([R(simb30,u),R(simb30-rm(simb,180,60),u)]),
 "netsp30":lambda u: R(rm(netsp,30),u),
 "sh7chg":lambda u: R(rm(sh,7)-rm(sh,90,30),u),
 "sh30chg":lambda u: R(rm(sh,30)-rm(sh,180,60),u),
 "-prem7_m_fund7":lambda u: R(-(rm(prem,7)*3-rm(fd,7)),u),
 "-prem30_m_fund30":lambda u: R(-(rm(prem,30)*3-rm(fd,30)),u),
 "-prem1":lambda u: R(-prem,u),
 "-prem7chg":lambda u: R(-(rm(prem,7)-rm(prem,30)),u),
 "-prem7":lambda u: R(-rm(prem,7),u),
 "div30abn":lambda u: R((rm(simb,30)-rm(pimb,30))-(rm(simb,180,60)-rm(pimb,180,60)),u),
 "-gap7":lambda u: R(-rm(gap,7),u),
}
for top,k in cfg:
    for n,f in S.items():
        run(n,f,top,k)
    print(top, time.time()-t0, flush=True)
t=show(rows); t.to_csv("results/spot/s02_engine1.csv",index=False)
