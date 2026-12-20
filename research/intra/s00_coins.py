import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import fable
import pandas as pd
from fable.data import load_d1x
p = load_d1x(dev=True, fields=["liq_rank"])
lr = p.liq_rank.loc["2020-10-01":]
ever = lr.columns[(lr <= 50).any()]
print(len(ever), "coins ever top50;", "ever top30:", int((lr <= 30).any().sum()))
(Path("results/intra/coins50.txt")).write_text("\n".join(ever))
# per year counts
for y in range(2021, 2026):
    print(y, int((lr.loc[str(y)] <= 50).any().sum()))
print(list(ever))
