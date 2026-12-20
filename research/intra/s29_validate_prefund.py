from common import *
import importlib, time
from fable.checks import validate, load_strategy
from fable.engine import backtest
cs = coins(50)
p = hp(["liq_rank","fund_charge","prem_avg","fund_last","fund_cum"], cs, start="2020-10-01")
print(p.close.shape, len(cs))
# compare with research version
mod = load_strategy(ROOT / "strategies/intra_prefund.py")
t = time.time(); w = mod.make_weights(p); print("make_weights", time.time()-t)
from fundlib2 import weights_from, schedule_from_cum, predicted_rate2
nxt, s2 = schedule_from_cum(p.fund_cum); sig = predicted_rate2(p.prem_avg, s2, p.fund_last)
w0 = weights_from(p, thr=0.003, k=2, size=0.10, nxt=nxt, settle2=s2, sig=sig)
print("max abs diff vs research version", float((w - w0).abs().max().max()), "nonzero cells", int((w!=0).sum().sum()), int((w0!=0).sum().sum()))
m = backtest(w, p, start="2021-01-01").metrics()
print("cagr", m["cagr"], "dd", m["max_dd"])
