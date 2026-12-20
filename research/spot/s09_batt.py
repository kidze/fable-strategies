from lib import *
from fable.checks import load_strategy
import importlib.util
def mod(path):
    s=importlib.util.spec_from_file_location("m",path); m=importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
out=[]
navs={}
for f in ("strategies/spot_flow_plus100.py","strategies/spot_flow_plus50.py"):
    m=mod(f); nm=f.split("_")[-1][:-3]
    for w in (0.0,m.W_SPOT):
        m.W_SPOT=w
        W=m.make_weights(p)
        tag=f"{nm.replace("plus","")} {'BASE(w=0)' if w==0 else 'SPOT(w=1)'}"
        r=score_book(W,p,label=tag); out.append(r); navs[tag]=r["_res"].nav.pct_change()
        r2=score_book(W,p,label=tag+" 2xfee",fee=0.002); out.append(r2)
        Wl=W.shift(1).fillna(0.0)
        r3=score_book(Wl,p,label=tag+" 1bar late"); out.append(r3)
        for s in ("2022-01-01","2023-01-01","2024-01-01","2025-01-01"):
            out.append(score_book(W,p,label=tag+f" start {s[:4]}",start=s))
t=table(out)
print(t[["case","cagr","max_dd","calmar","sharpe","cagr_x5","top1","up%","price","fund","long","short","y21","y22","y23","y24","y25"]].round(3).to_string(index=False))
R=pd.DataFrame(navs).loc["2021-01-02":]
for nm in ("plus100","plus50"):
    a=R[f"{nm.replace(chr(112)+chr(108)+chr(117)+chr(115),chr(0x27)*0)} SPOT(w=1)"]; b=R[f"{nm.replace(chr(112)+chr(108)+chr(117)+chr(115),chr(0x27)*0)} BASE(w=0)"]
    d=a-b; tt=d.mean()/d.std()*np.sqrt(len(d))
    print(nm,"corr",round(a.corr(b),3),"paired daily diff mean %.4f%% t=%.2f"%(d.mean()*100,tt), "annual diff %.1f%%"%(d.mean()*365*100))
    # by year
    print("  by year t:",{y:round(g.mean()/g.std()*np.sqrt(len(g)),2) for y,g in d.groupby(d.index.year)})
    # block bootstrap of Sharpe difference
    rng=np.random.default_rng(0); n=len(d); bl=20; x=a.values; y=b.values; ds=[]
    for _ in range(2000):
        st=rng.integers(0,n-bl,n//bl); ii=(st[:,None]+np.arange(bl)).ravel()
        xa,yb=x[ii],y[ii]; ds.append(xa.mean()/xa.std()-yb.mean()/yb.std())
    ds=np.array(ds)*np.sqrt(365); print("  bootstrap Sharpe diff mean %.2f, 5-95%% [%.2f, %.2f], P(<0)=%.2f"%(ds.mean(),*np.percentile(ds,[5,95]),(ds<0).mean()))
