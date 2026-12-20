from common import *
import time
t=time.time()
cs = ever_top(15)
print(len(cs))
p = hp(["qvol","tbq","liq_rank","fund_charge","fund_ph","prem","open"], cs)
print(time.time()-t, p.close.shape, p.close.dtypes.iloc[0])
import os

print(p.index[0], p.index[-1])
print(p.fund_ph.iloc[-5:, :5])
print(p.fund_charge.loc["2023-01-01 00:00":"2023-01-01 09:00", ["btc","eth","1000pepe"]])
print(p.liq_rank.loc["2023-01-01 00:00":"2023-01-01 02:00", ["btc","eth"]])
