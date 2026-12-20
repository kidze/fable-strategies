import sys,time; sys.path.insert(0,"C:/fable-strategies/research/timing")
from lib import *
p=load(["close","valid","liq_rank","fund_charge"])
A=pd.read_parquet("research/timing/agg.parquet"); T=pd.read_parquet("research/timing/tgt.parquet")
R=Runner(p,T)
for t in ["btc","t10"]:
    ix=own_index(T,t); sig=(ix>ix.rolling(50).mean()).astype(float)
    t0=time.time(); r=R.run(sig,t); print(t,time.time()-t0, summ(r,sig))
