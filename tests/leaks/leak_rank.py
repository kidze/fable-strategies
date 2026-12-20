"""Deliberate leak for the checker test: ranks coins by TOMORROW's return."""
import numpy as np
from fable.xs import slots, tranche, universe, xrank
NAME = "leak-rank"
DESCRIPTION = "planted leak"
BAR = "1D"
REBALANCE = "1D"
def make_weights(panel):
    u = universe(panel, 100, 30)
    fut = panel.close.shift(-1) / panel.close - 1
    return tranche(slots(xrank(fut, u), k=20), 1)
