"""Order-flow book (lead_flow_v1) plus a light fade of the crowd's long/short ratios (daily bars)."""
import numpy as np

from fable.xs import combo, slots, tranche, universe, xrank

NAME = "pos-flow-plus-crowd-fade"
DESCRIPTION = ("Market-neutral long-short across the 100 most traded perps. Score = the lead order-flow score "
               "(30d taker imbalance, its rise vs 180d, low 7d funding) plus a quarter-weight vote for the crowd "
               "fade: coins whose 7-day mean log long/short ratio is LOW (all accounts, top accounts, top "
               "positions) are bought, coins where it is HIGH (everybody long) are sold. Long 20 / short 20, "
               "seven overlapping daily tranches, daily re-size. Edge: crowded-long coins are paid for by the "
               "crowd through funding and drift down; crowded-short coins squeeze. Needs positioning data "
               "(2022+; before that the book is the plain flow book).")
BAR = "1D"
REBALANCE = "1D"
TOP, MIN_AGE, K, HOLD, W_CROWD, WIN, MIN_COVER = 100, 30, 20, 7, 0.25, 7, 50


def _lg(x):
    return np.log(x.where(x > 0))


def make_weights(panel):
    u = universe(panel, TOP, MIN_AGE)
    imb = 2 * panel.tbq / panel.qvol.replace(0, np.nan) - 1
    lvl = imb.rolling(30, min_periods=15).mean()
    abn = lvl - imb.rolling(180, min_periods=60).mean()
    fc = panel.fund_cum.ffill()
    carry = -(fc - fc.shift(7)) / 7
    flow = combo([xrank(lvl, u), xrank(abn, u), xrank(carry, u)])
    crowd = [xrank(_lg(getattr(panel, f)).rolling(WIN, min_periods=WIN // 2).mean(), u)
             for f in ("glob_acct_lsr", "top_acct_lsr", "top_pos_lsr")]
    fade = -combo(crowd)                                   # a coin needs all three ratios to be scored
    both = combo([flow, fade], [1.0, W_CROWD])
    covered = fade.notna().sum(axis=1) >= MIN_COVER          # days with too few coins carrying positioning: flow only
    score = both.where(covered, flow, axis=0)
    return tranche(slots(score, k=K), HOLD)
