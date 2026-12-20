"""R02: do the strongest daily cross-sectional features make MONEY (mean returns, not ranks)?
Top-minus-bottom quintile, equal weight, dollar-neutral (gross 2 -> stats per 1 of gross = /2),
re-set every 1 or 7 days, 10 bps per side on turnover. No funding yet. Dev data only.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fable  # noqa: F401,E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from fable.data import load_d1  # noqa: E402
from fable.research import quantile_weights, spread_stats  # noqa: E402
from r01_daily_factor_map import features  # noqa: E402

pd.set_option("display.width", 250, "display.max_rows", 400, "display.max_columns", 40)
p = load_d1(dev=True)
age = p.valid.cumsum()
F = features(p)
names = ["corr60", "ivol30", "max30", "vol30", "vol90", "age", "amihud30", "beta60", "near_hi30", "near_hi90",
         "imb7", "imb30", "ret1", "ret3", "ret7", "resid3", "pv7", "skew30", "near_lo90", "tstat90", "ret30", "ret90",
         "vol_trend", "liq_rank", "uwick", "clv7"]
rows = []
for uname, lo, hi in (("top50", 1, 50), ("top20", 1, 20), ("r21-100", 21, 100)):
    mask = (p.liq_rank >= lo) & (p.liq_rank <= hi) & (age >= 30) & p.valid
    for n in names:
        for hold in (1, 7):
            w = quantile_weights(F[n], mask, q=0.2, min_n=10) / 2.0      # gross 1: +0.5 long / -0.5 short
            st = spread_stats(w, p.close, fee=0.001, hold=hold, start="2021-01-01")
            rows.append({"universe": uname, "feature": n, "hold": hold, **st})
t = pd.DataFrame(rows)
t.to_csv("results/r02_spreads.csv", index=False)
for uname in ("top50", "top20", "r21-100"):
    for hold in (1, 7):
        s = t[(t.universe == uname) & (t.hold == hold)].set_index("feature").drop(columns=["universe", "hold"])
        s = s.reindex(s.sharpe_net.abs().sort_values(ascending=False).index)
        print(f"\n=== {uname}, re-set every {hold}d: long top quintile / short bottom quintile by feature (per 1 gross) ===")
        print(s.round(3).to_string())
