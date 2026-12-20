import sys; sys.path.insert(0, "research/pos")
from lib import *
from fable.checks import validate
p = load()
for f in ("pos_flow_crowd", "pos_crowd_fade"):
    c = validate(f"strategies/{f}.py", p)
