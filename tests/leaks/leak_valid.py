"""Deliberate leak for the checker test: drops coins that will stop trading within 5 days (future valid)."""
import numpy as np
from fable.xs import combo, slots, tranche, universe, xrank
NAME = "leak-valid"
DESCRIPTION = "planted leak"
BAR = "1D"
REBALANCE = "1D"
def make_weights(panel):
    u = universe(panel, 100, 30)
    alive = panel.valid.shift(-5, fill_value=True)
    imb = 2 * panel.tbq / panel.qvol.replace(0, np.nan) - 1
    return tranche(slots(xrank(imb.rolling(30, min_periods=15).mean(), u & alive), k=20), 7)
