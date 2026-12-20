"""BTC order-flow gate on BTC+ETH (daily bars). Long/flat, one signal, three parameters (n=45, w=365, q=0.75)."""
import numpy as np
import pandas as pd

NAME = "btcflow-gate"
DESCRIPTION = ("Long BTC and ETH (half each, no leverage) only while Bitcoin's 45-day taker buy/sell imbalance sits in the "
               "top quarter of its own last-365-day range (persistent aggressive buying = a strong-demand regime); flat "
               "otherwise. Never short: low flow gave no short edge.")
BAR = "1D"
REBALANCE = "1D"
N, W, Q, SIZE = 45, 365, 0.75, 1.0


def _pct(x, w, minp):
    return x.rolling(w, min_periods=minp).apply(lambda a: (a <= a[-1]).mean(), raw=True)


def make_weights(panel):
    qv = panel.f["qvol"]["btc"]
    tb = panel.f["tbq"]["btc"]
    imb = 2 * tb.rolling(N).sum() / qv.rolling(N).sum().replace(0, np.nan) - 1
    pr = _pct(imb, W, 180)
    on = ((pr > Q) & pr.notna()).astype(float)
    w = pd.DataFrame(0.0, index=panel.index, columns=panel.coins)
    w["btc"] = 0.5 * SIZE * on
    w["eth"] = 0.5 * SIZE * on
    return w
