from lib import *
res=[]
for coin in ("btc","eth","sol"):
    r=np.log(c[coin])
    sg={"simb7":rm(simb,7)[coin],"simb30":rm(simb,30)[coin],"pimb7":rm(pimb,7)[coin],"pimb30":rm(pimb,30)[coin],
        "netsp7":rm(netsp,7)[coin],"netsp30":rm(netsp,30)[coin],"sh7chg":(rm(sh,7)-rm(sh,90,30))[coin],
        "prem1":prem[coin],"prem7":rm(prem,7)[coin],"prem30":rm(prem,30)[coin],"gap7":rm(gap,7)[coin],
        "prem7-fund":(rm(prem,7)*3-rm(fd,7))[coin]}
    for h in (1,7,30):
        fw=(r.shift(-h)-r)
        for n,s in sg.items():
            # trailing 365d percentile rank (no look-ahead)
            pr=s.rolling(365,min_periods=120).apply(lambda a:(a[:-1]<a[-1]).mean(),raw=True)
            d=pd.DataFrame({"s":s,"pr":pr,"f":fw}).loc["2021-01-01":"2025-12-19"].dropna()
            if len(d)<200: continue
            d=d.iloc[::h]
            cs=d.s.corr(d.f,method="spearman"); cp=d.pr.corr(d.f,method="spearman")
            res.append((coin,h,n,len(d),cs,cs*np.sqrt(len(d)),cp,cp*np.sqrt(len(d))))
t=pd.DataFrame(res,columns=["coin","h","sig","n","rho","t","rho_pr","t_pr"])
pv=t.pivot_table(index=["sig"],columns=["coin","h"],values="t").round(1)
print(pv.to_string())
print(t.pivot_table(index=["sig"],columns=["coin","h"],values="t_pr").round(1).to_string())
