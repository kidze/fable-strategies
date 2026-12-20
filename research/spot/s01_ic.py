from lib import *
import time
t0=time.time()
feats = {
 "pimb7":rm(pimb,7),"pimb30":rm(pimb,30),"pimb30abn":rm(pimb,30)-rm(pimb,180,60),
 "simb7":rm(simb,7),"simb14":rm(simb,14),"simb30":rm(simb,30),"simb60":rm(simb,60),
 "simb7abn":rm(simb,7)-rm(simb,180,60),"simb14abn":rm(simb,14)-rm(simb,180,60),"simb30abn":rm(simb,30)-rm(simb,180,60),"simb60abn":rm(simb,60)-rm(simb,180,60),
 "div7":rm(simb,7)-rm(pimb,7),"div30":rm(simb,30)-rm(pimb,30),"div30abn":(rm(simb,30)-rm(pimb,30))-(rm(simb,180,60)-rm(pimb,180,60)),
 "sh30":rm(sh,30),"sh30chg":rm(sh,30)-rm(sh,180,60),"sh7chg":rm(sh,7)-rm(sh,90,30),
 "netsp7":rm(netsp,7),"netsp30":rm(netsp,30),"netsp30abn":rm(netsp,30)-rm(netsp,180,60),
 "prem1":prem,"prem7":rm(prem,7),"prem30":rm(prem,30),"prem7chg":rm(prem,7)-rm(prem,30),"prem_mom":rm(prem,30)-rm(prem,90,30),"prem30abn":rm(prem,30)-rm(prem,180,60),
 "fund7":rm(fd,7),"fund30":rm(fd,30),
 "prem7_m_fund7":rm(prem,7)*3-rm(fd,7),"prem30_m_fund30":rm(prem,30)*3-rm(fd,30),
 "gap1":gap,"gap7":rm(gap,7),"gap30":rm(gap,30),
}
out=[]
for top in (100,50):
    u=U(top)
    for h in (1,3,7,14,30):
        fw=fwd_ret(c,h)
        for n,f in feats.items():
            ic=rank_ic(f,fw,u).loc["2021-01-01":"2025-12-19"]
            s=ic_summary(ic,h); s.update(feature=n,h=h,top=top); out.append(s)
t=pd.DataFrame(out)
t.to_csv("results/spot/s01_ic.csv",index=False)
for top in (100,50):
    pv=t[t.top==top].pivot(index="feature",columns="h",values="ic")
    pt=t[t.top==top].pivot(index="feature",columns="h",values="t")
    print("TOP",top,"IC (x100) | t");print(pd.concat([(pv*100).round(2),pt.round(1)],axis=1,keys=["ic","t"]).to_string())
print(time.time()-t0)
