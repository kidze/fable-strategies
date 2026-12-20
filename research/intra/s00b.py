import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import fable
import pandas as pd
from fable.data import load_d1x
p = load_d1x(dev=True, fields=["liq_rank"])
lr = p.liq_rank.loc["2020-10-01":]
for t in (10,15,20,25,30):
    print(t, int((lr <= t).any().sum()))
ev = lr.columns[(lr <= 25).any()]
Path("results/intra/coins25.txt").write_text("\n".join(ev))
ev = lr.columns[(lr <= 30).any()]
Path("results/intra/coins30.txt").write_text("\n".join(ev))
