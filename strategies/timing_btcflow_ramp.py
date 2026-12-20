"""BTC order-flow ramp on BTC+ETH (daily bars): exposure scaled 0..1 by the flow percentile."""
import numpy as np
import pandas as pd

NAME = "btcflow-ramp"
DESCRIPTION = ("Same signal as btcflow-gate (Bitcoin's 45-day taker buy/sell imbalance vs its own last 365 days) but the "
               "exposure to BTC+ETH (half each) rises linearly from 0 at the 60th percentile to 100% at the 90th, so the "
               "book scales in and out instead of switching. Long or flat only.")
BAR = "1D"
REBALANCE = "1D"
N, W, A, B, SIZE = 45, 365, 0.60, 0.90, 1.0


def _pct(x, w, minp):
    return x.rolling(w, min_periods=minp).apply(lambda a: (a <= a[-1]).mean(), raw=True)


def make_weights(panel):
    qv = panel.f["qvol"]["btc"]
    tb = panel.f["tbq"]["btc"]
    imb = 2 * tb.rolling(N).sum() / qv.rolling(N).sum().replace(0, np.nan) - 1
    pr = _pct(imb, W, 180)
    e = ((pr - A) / (B - A)).clip(0.0, 1.0).where(pr.notna(), 0.0)
    e = (e * 20).round() / 20          # 5% steps: no daily micro-trades
    w = pd.DataFrame(0.0, index=panel.index, columns=panel.coins)
    w["btc"] = 0.5 * SIZE * e
    w["eth"] = 0.5 * SIZE * e
    return w
