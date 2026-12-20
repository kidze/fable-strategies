from lib import *
from fable.checks import validate
p = load_d1x(dev=True)
for f in ("trend_ens_flat", "trend_donchian", "trend_bear_short"):
    card = validate(f"../../strategies/{f}.py", p)
