import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import fable  # noqa
import numpy as np
import pandas as pd
from fable.data import load_h1, load_d1x

pd.set_option("display.width", 250, "display.max_columns", 50, "display.max_rows", 200)

def coins(n):
    return (ROOT / f"results/intra/coins{n}.txt").read_text().split("\n")

def ever_top(n):
    p = load_d1x(dev=True, fields=["liq_rank"])
    lr = p.liq_rank.loc["2020-10-01":]
    ev = list(lr.columns[(lr <= n).any()])
    return ev

def hp(fields, cs, start="2020-10-01"):
    return load_h1(dev=True, fields=fields, coins=cs, start=start)
