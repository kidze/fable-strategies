from lib import *
from fable.checks import validate
import sys
for f in ("strategies/spot_flow_plus100.py","strategies/spot_flow_plus50.py"):
    card=validate(f,p); print(f, {k:(round(v,3) if isinstance(v,float) else v) for k,v in card.items() if not isinstance(v,(dict,list,pd.DataFrame))})
