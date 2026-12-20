"""Order-flow + funding long-short, version 1 (daily bars). Lead candidate under audit, not final."""
import numpy as np

from fable.xs import combo, slots, tranche, universe, xrank

NAME = "flow-carry-ls-v1"
DESCRIPTION = ("Market-neutral long-short across the 100 most traded perps. Score = rank of 30-day taker-buy "
               "imbalance + rank of its rise against the coin's own 180-day level + rank of low 7-day funding. "
               "Long the 30 best, short the 30 worst, equal sizes, seven overlapping daily tranches, every "
               "position re-sized once a day at 00:00 UTC. Edge: persistent aggressive buying/selling keeps "
               "moving the price for weeks, and the book is paid funding on both legs.")
BAR = "1D"
REBALANCE = "1D"
TOP, MIN_AGE, K, HOLD = 100, 30, 30, 7


def make_weights(panel):
    u = universe(panel, TOP, MIN_AGE)
    imb = 2 * panel.tbq / panel.qvol.replace(0, np.nan) - 1
    lvl = imb.rolling(30, min_periods=15).mean()
    abn = lvl - imb.rolling(180, min_periods=60).mean()
    fc = panel.fund_cum.ffill()
    carry = -(fc - fc.shift(7)) / 7
    score = combo([xrank(lvl, u), xrank(abn, u), xrank(carry, u)])
    return tranche(slots(score, k=K), HOLD)
