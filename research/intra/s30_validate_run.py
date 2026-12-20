from common import *
from fable.checks import validate
import sys
name = sys.argv[1]
cs = coins(50)
p = hp(["liq_rank","fund_charge","prem_avg","fund_last","fund_cum"], cs, start="2020-10-01")
card = validate(ROOT / f"strategies/{name}.py", p)
print(card["pass"], card["problems"])
