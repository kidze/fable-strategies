import sys; sys.path.insert(0, ".")
import fable, time
from fable.data import load_d1x
import numpy as np
t=time.time()
p = load_d1x(dev=True)
print(time.time()-t, p.index[0], p.index[-1], len(p.index), len(p.coins))
print(p.fields)
for f in ["oi_usd","glob_acct_lsr","top_pos_lsr","prem_avg","fund_cum","tbq","liq_rank","sp_close"]:
    x=p.f[f]; print(f, x.notna().sum(axis=1).iloc[[0,365,730,1100,1500,1800]].tolist())
