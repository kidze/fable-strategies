import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import fable
import numpy as np, pandas as pd
from fable.data import load_d1x
p = load_d1x(dev=True)
print(p.close.shape, p.index[0], p.index[-1])
for f in ["oi","oi_usd","top_acct_lsr","top_pos_lsr","glob_acct_lsr","taker_lsr","prem","qvol"]:
    x = p.f[f]
    print(f, x.loc["2022":].notna().sum(axis=1).median(), x.loc["2022":].stack().describe()[["mean","50%","min","max"]].round(3).tolist())
