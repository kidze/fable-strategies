"""Standalone fade of the crowd's long/short ratios (daily bars)."""
import numpy as np

from fable.xs import combo, slots, tranche, universe, xrank

NAME = "pos-crowd-fade"
DESCRIPTION = ("Market-neutral long-short across the 100 most traded perps. Score = minus the rank of the "
               "7-day mean log long/short ratio, averaged over all accounts, top-trader accounts and top-trader "
               "positions. Short the 20 coins where everybody is long (they also pay positive funding to the "
               "short), long the 20 where the crowd is short. Seven overlapping daily tranches, daily re-size. "
               "Needs positioning data (2022+). Part of the long-leg profit is squeezes (MYX, TRB).")
BAR = "1D"
REBALANCE = "1D"
TOP, MIN_AGE, K, HOLD, WIN = 100, 30, 20, 7, 7


def _lg(x):
    return np.log(x.where(x > 0))


def make_weights(panel):
    u = universe(panel, TOP, MIN_AGE)
    crowd = [xrank(_lg(getattr(panel, f)).rolling(WIN, min_periods=WIN // 2).mean(), u)
             for f in ("glob_acct_lsr", "top_acct_lsr", "top_pos_lsr")]
    return tranche(slots(-combo(crowd), k=K), HOLD)
