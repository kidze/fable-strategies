import sys,time; sys.path.insert(0,"C:/fable-strategies/research/timing")
from lib import *
p=load(["close","valid","liq_rank","fund_charge"])
T=pd.read_parquet("research/timing/tgt.parquet")
R=Runner(p,T)
ix=own_index(T,"btc"); sig=(ix>ix.rolling(50).mean()).astype(float)
r=R.run(sig,"btc")
nav=r.nav
m=nav.resample("ME").last().pct_change()
sim=(sig.shift(1)*T.btc).loc["2021":].resample("ME").apply(lambda x:(1+x).prod()-1)
print(pd.DataFrame({"engine":m,"naive":sim}).loc["2021-10":"2022-12"].round(3))
print(sig.loc["2021-11":"2022-12"].astype(int).diff().abs().sum())
