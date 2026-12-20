"""Order-flow long-short, version 0 (daily bars). Not final: the first file used to exercise the checks."""
import numpy as np
import pandas as pd

from fable.xs import combo, slots, tranche, universe, xrank

NAME = "flow-ls-v0"
DESCRIPTION = ("Market-neutral: long the 20 liquid coins with the most persistent aggressive buying (30-day taker "
               "imbalance, plus its rise against the coin's own 180-day level), short the 20 with the most selling. "
               "Seven overlapping daily tranches, every position re-sized once a day.")
BAR = "1D"
REBALANCE = "1D"
TOP, MIN_AGE, K, HOLD = 100, 30, 20, 7


def make_weights(panel):
    u = universe(panel, TOP, MIN_AGE)
    imb = 2 * panel.tbq / panel.qvol.replace(0, np.nan) - 1
    lvl = imb.rolling(30, min_periods=15).mean()
    abn = lvl - imb.rolling(180, min_periods=60).mean()
    score = combo([xrank(lvl, u), xrank(abn, u)])
    return tranche(slots(score, k=K), HOLD)
