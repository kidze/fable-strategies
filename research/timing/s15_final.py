import sys; sys.path.insert(0,"C:/fable-strategies/research/timing")
from lib import *
import importlib.util
from fable.engine import backtest
p=load_d1x(dev=True)
T=pd.read_parquet("research/timing/tgt.parquet")
pd.set_option("display.width",250); pd.set_option("display.max_rows",300)
def mod(f):
    s=importlib.util.spec_from_file_location(f,f"strategies/{f}.py"); m=importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
def bt(w,start="2021-01-01",fee=None,late=0):
    if late: w=w.shift(late).fillna(0.0)
    kw={} if fee is None else {"fee":fee}
    return backtest(w,p,start=start,rebalance="1D",**kw)
def line(r):
    m=r.metrics(); nav=r.nav; dr=nav.pct_change().dropna()
    best5=dr.nlargest(5).index; dr2=dr.drop(best5); yrs=len(dr2)/365.25
    c5=(1+dr2).prod()**(1/yrs)-1
    py=" ".join(f"{k[-2:]}:{v:+.0%}" for k,v in m["per_year"].items())
    return dict(cagr=m["cagr"],mdd=m["max_dd"],calmar=m["calmar"],sharpe=m["sharpe"],exp=m["exposure"],turn=m["turnover_per_year"],fills=m["n_fills"],cagr_no5best=c5,fund=m["funding_paid"],py=py)
res={}
def full(name,w):
    res[(name,"base")]=line(bt(w))
    res[(name,"fee2x")]=line(bt(w,fee=0.002))
    res[(name,"late1bar")]=line(bt(w,late=1))
    for y in (2022,2023,2024,2025): res[(name,f"start{y}")]=line(bt(w,start=f"{y}-01-01"))
for f in ("timing_btcflow_gate","timing_btcflow_ramp","timing_btcflow_top10"):
    m=mod(f); w=m.make_weights(p); full(f,w)
    on=(w.abs().sum(axis=1)>0); print(f,"round trips",int((on.loc["2021":].astype(int).diff()==1).sum()),"days in market",round(on.loc["2021":].mean(),3))
# benchmarks on 50/50 BTC+ETH
cols=p.coins; z=pd.DataFrame(0.0,index=p.index,columns=cols)
bh=z.copy(); bh["btc"]=0.5; bh["eth"]=0.5
sm=z.copy()
for c in ("btc","eth"):
    c_=p.f["close"][c]; sm[c]=0.5*(c_>c_.rolling(50).mean()).astype(float)
full("BENCH_bh_btceth",bh); full("BENCH_sma50_btceth",sm)
# sma50 sized to same exposure? also 100-day
sm100=z.copy()
for c in ("btc","eth"):
    c_=p.f["close"][c]; sm100[c]=0.5*(c_>c_.rolling(100).mean()).astype(float)
full("BENCH_sma100_btceth",sm100)
R=pd.DataFrame(res).T
R.to_csv("results/timing/s15_final.csv")
print(R[["cagr","mdd","calmar","sharpe","exp","turn","cagr_no5best","py"]].round(3).to_string())
# neighbours for the gate on BTC+ETH
rows=[]
q_=p.f["qvol"]["btc"]; t_=p.f["tbq"]["btc"]
for n in (30,40,45,50,60):
    imb=2*t_.rolling(n).sum()/q_.rolling(n).sum()-1
    for w_ in (270,365,450):
        pr=rpct(imb,w_,180)
        for q in (0.67,0.7,0.75,0.8,0.85):
            on=((pr>q)&pr.notna()).astype(float)
            w=z.copy(); w["btc"]=0.5*on; w["eth"]=0.5*on
            m=bt(w).metrics(); rows.append(dict(n=n,w=w_,q=q,cagr=m["cagr"],mdd=m["max_dd"],calmar=m["calmar"],rt=int((on.loc["2021":].diff()==1).sum())))
N_=pd.DataFrame(rows); N_.to_csv("results/timing/s15_neighbours.csv",index=False)
print(N_.pivot_table(index=["w","n"],columns="q",values="calmar").round(2))
print(N_.pivot_table(index=["w","n"],columns="q",values="mdd").round(2))
print(N_.pivot_table(index=["w","n"],columns="q",values="cagr").round(2))
print("share of 75 neighbours with Calmar > bench sma50:",(N_.calmar>R.loc[("BENCH_sma50_btceth","base"),"calmar"]).mean(),"median calmar",N_.calmar.median(),"min",N_.calmar.min())
