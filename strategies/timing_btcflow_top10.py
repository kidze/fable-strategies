"""BTC order-flow gate on the equal-weight top-10 liquid coins (daily bars). Long/flat."""
import numpy as np
import pandas as pd

NAME = "btcflow-top10"
DESCRIPTION = ("The btcflow-gate signal (Bitcoin's 45-day taker imbalance in the top quarter of its last 365 days) applied "
               "to the whole large-cap market: long the 10 most traded perps (point-in-time liq_rank, equal weight, total "
               "60% of the account) while it is on, flat otherwise. Tests whether Bitcoin's flow times the market, not just BTC.")
BAR = "1D"
REBALANCE = "1D"
N, W, Q, SIZE, TOP = 45, 365, 0.75, 0.6, 10


def _pct(x, w, minp):
    return x.rolling(w, min_periods=minp).apply(lambda a: (a <= a[-1]).mean(), raw=True)


def make_weights(panel):
    qv = panel.f["qvol"]["btc"]
    tb = panel.f["tbq"]["btc"]
    imb = 2 * tb.rolling(N).sum() / qv.rolling(N).sum().replace(0, np.nan) - 1
    pr = _pct(imb, W, 180)
    on = ((pr > Q) & pr.notna()).astype(float)
    m = ((panel.f["liq_rank"] <= TOP) & panel.f["valid"]).astype(float)
    m = m.div(m.sum(axis=1).replace(0, np.nan), axis=0).fillna(0.0)
    return m.mul(on * SIZE, axis=0)
