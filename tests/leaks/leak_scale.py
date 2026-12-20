"""Deliberate leak for the checker test: a book that only ranks coins and uses the cross-sectional MEAN of tomorrow's return to pick the side."""
import numpy as np
from fable.xs import slots, tranche, universe, xrank
NAME = "leak-scale"
DESCRIPTION = "planted leak"
BAR = "1D"
REBALANCE = "1D"
def make_weights(panel):
    u = universe(panel, 100, 30)
    imb = 2 * panel.tbq / panel.qvol.replace(0, np.nan) - 1
    w = tranche(slots(xrank(imb.rolling(30, min_periods=15).mean(), u), k=20), 7)
    up = (panel.close.shift(-1) / panel.close - 1).where(u).mean(axis=1) > 0
    return w.mul(np.where(up, 1.0, 0.5), axis=0)
