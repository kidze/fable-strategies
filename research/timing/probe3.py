import sys; sys.path.insert(0,"C:/fable-strategies/research/timing")
from lib import *
from fable.engine import backtest
p=load(["close","valid","liq_rank","fund_charge"])
sp,keep=small_panel(p)
w=book_weights(pd.Series(1.0,index=sp.index),"btc",sp)
r=backtest(w,sp,start="2021-01-01")
print(r.nav.resample("QE").last().round(0).to_string()); print(r.gross.resample("QE").max().round(2).to_string())
print(sp.f["fund_charge"]["btc"].loc["2021":].describe())
print(sp.f["fund_charge"]["btc"].loc["2021":].abs().nlargest(5))
r2=backtest(w,sp,start="2021-01-01",funding=False); print(r2.metrics()["cagr"], r2.metrics()["max_dd"])
