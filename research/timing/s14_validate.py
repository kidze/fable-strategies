import sys; sys.path.insert(0,"C:/fable-strategies/research/timing")
from lib import *
from fable.checks import validate
p=load_d1x(dev=True)
for f in ("timing_btcflow_gate","timing_btcflow_ramp","timing_btcflow_top10"):
    print("=====",f)
    card=validate(f"strategies/{f}.py",p)
    print({k:(v if not isinstance(v,(dict,list)) else "...") for k,v in card.items()})
