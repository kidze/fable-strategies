"""Perp order flow + SPOT order flow long-short, top-50 coins that have a Binance spot pair (daily bars)."""
import numpy as np

from fable.xs import combo, slots, tranche, universe, xrank

NAME = "spot-flow-plus-50"
DESCRIPTION = ("Market-neutral long-short across the 50 most traded perps that also have a Binance spot pair that day. "
               "Score = lead flow score (rank of 30d perp taker imbalance, of its rise over its own 180d level, of low "
               "7d funding) plus equal-total weight on the same two ranks of SPOT taker imbalance. Long the 10 best, "
               "short the 10 worst, 7 overlapping daily tranches, re-sized daily. Edge: persistent aggressive buying "
               "on the spot venue (the cash holders, no leverage) confirms perp buying and moves price for weeks.")
BAR = "1D"
REBALANCE = "1D"
TOP, MIN_AGE, K, HOLD, W_SPOT = 50, 30, 10, 7, 1.0


def make_weights(panel):
    has_spot = panel.sp_close.notna() & (panel.sp_qvol > 0)
    u = universe(panel, TOP, MIN_AGE) & has_spot
    q = panel.qvol.replace(0, np.nan)
    pimb = 2 * panel.tbq / q - 1
    simb = (2 * panel.sp_tbq / panel.sp_qvol.replace(0, np.nan) - 1).where(has_spot)
    lvl = pimb.rolling(30, min_periods=15).mean()
    abn = lvl - pimb.rolling(180, min_periods=60).mean()
    slvl = simb.rolling(30, min_periods=15).mean()
    sabn = slvl - simb.rolling(180, min_periods=60).mean()
    fc = panel.fund_cum.ffill()
    carry = -(fc - fc.shift(7)) / 7
    ranks = [xrank(lvl, u), xrank(abn, u), xrank(carry, u), xrank(slvl, u), xrank(sabn, u)]
    score = combo(ranks, [1, 1, 1, W_SPOT / 2, W_SPOT / 2])
    return tranche(slots(score, k=K), HOLD)
