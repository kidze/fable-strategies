"""Pre-funding squeeze: fade the coins whose funding is about to be extreme, for the two hours into the settlement.

Panel: hourly (BAR "1h"), coins = every coin that was ever in the top 50 by liq_rank
(results/intra/coins50.txt, 376 coins), fields close valid liq_rank prem_avg fund_last fund_cum (+ fund_charge for the engine).
"""
import numpy as np
import pandas as pd

NAME = "pre-funding fade"
DESCRIPTION = ("Two hours before a funding settlement, for each of the 50 most traded perps, estimate the coming funding "
               "rate from the average premium since the last settlement (Binance formula). If it is above +0.3% (or below -0.3%) "
               "per interval, short (long) the coin with 10% of the account until the settlement bar closes: the position "
               "collects the funding and the price tends to be pushed our way into the settlement (paying side closes early), "
               "then snaps back right after it. Edge lives in the last 2 hours; exit must be at the settlement.")
BAR = "1h"
REBALANCE = None

THR = 0.003      # |estimated funding per interval| needed
K = 2            # enter this many bars before the settlement bar
SIZE = 0.10      # share of the account per position
RK = 50          # liquidity rank cap (point in time)
MIN_AGE = 24 * 30
MAX_GROSS = 1.0
I_RATE = 1e-4    # Binance interest component per 8h


def make_weights(panel):
    idx = panel.index
    coins = panel.coins
    T, N = len(idx), len(coins)
    valid = panel.valid.to_numpy(dtype=bool)
    age = np.cumsum(valid, axis=0)
    rank = panel.liq_rank.to_numpy(dtype=np.float64)
    elig_all = (rank <= RK) & valid & (age >= MIN_AGE)
    cum = np.nan_to_num(panel.fund_cum.to_numpy(dtype=np.float64), nan=0.0)
    pa_all = panel.prem_avg.to_numpy(dtype=np.float64)
    fl_all = panel.fund_last.to_numpy(dtype=np.float64)
    ar = np.arange(T)
    W = np.zeros((T, N))
    for j in range(N):
        elig = elig_all[:, j]
        if not elig.any():
            continue
        # settlement rows as seen in fund_cum (it moves one bar after the bar whose close is the settlement)
        d = np.zeros(T)
        d[1:] = cum[1:, j] - cum[:-1, j]
        s = np.abs(d) > 1e-12
        if s.sum() < 3:
            continue
        last = np.maximum.accumulate(np.where(s, ar, -1))                  # last settlement row <= t
        s_rows = np.flatnonzero(s)
        prev_of = np.full(T, -1)
        prev_of[s_rows[1:]] = s_rows[:-1]
        prv = np.where(last >= 0, prev_of[np.maximum(last, 0)], -1)         # settlement row before that
        nxt = np.where((last >= 0) & (prv >= 0), last + (last - prv) - 1 - ar, -1)   # bars until the next settlement bar
        # estimated funding of the running interval from the average premium since the last settlement
        pa = pa_all[:, j]
        ok = np.isfinite(pa)
        cs = np.cumsum(np.where(ok, pa, 0.0))
        cn = np.cumsum(ok.astype(np.float64))
        cs_prev = np.concatenate([[0.0], cs[:-1]])
        cn_prev = np.concatenate([[0.0], cn[:-1]])
        li = np.maximum(last, 0)
        with np.errstate(invalid="ignore", divide="ignore"):
            pred = (cs - cs_prev[li]) / (cn - cn_prev[li])
        pred = np.where(last >= 0, pred, np.nan)
        pred = pred + np.clip(I_RATE - pred, -5e-4, 5e-4)
        sig = np.where(np.isfinite(pred), pred, fl_all[:, j])
        big = elig & np.isfinite(sig) & (np.abs(sig) >= THR)
        entry = np.where(big & (nxt == K), -np.sign(sig), 0.0)
        held = entry.copy()
        for m in range(1, K):
            src = np.zeros(T)
            src[m:] = entry[:-m]
            held += np.where(nxt == K - m, src, 0.0)
        W[:, j] = held * SIZE
    g = np.abs(W).sum(axis=1)
    sc = np.where(g > MAX_GROSS, MAX_GROSS / np.where(g > 0, g, 1.0), 1.0)
    W *= sc[:, None]
    return pd.DataFrame(W, index=idx, columns=coins)
