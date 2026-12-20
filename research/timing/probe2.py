import sys; sys.path.insert(0,"C:/fable-strategies/research/timing")
from lib import *
from fable.engine import backtest
p=load(["close","valid","liq_rank","fund_charge"])
sp,keep=small_panel(p); print(len(keep),keep)
A=pd.read_parquet("research/timing/agg.parquet")
for t in ["btc","eth","t10"]:
    for nm,sig,rb in [("bh",pd.Series(1.0,index=sp.index),"1D"),("sma50",(A.btc_ma50>0).astype(float),"1D")]:
        w=book_weights(sig,t,sp)
        r=backtest(w,sp,start="2021-01-01",rebalance=rb)
        m=r.metrics()
        if nm=="bh" and t=="btc": print(m)
        print(t,nm,{k:round(m[k],3) for k in ("cagr","max_dd","calmar","sharpe","n_trades") if k in m})
