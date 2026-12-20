"""Account simulator. ONE account, marked on every bar close of the panel it runs on
(5-minute panel = marked every 5 minutes).

Rules (tests/test_engine.py proves them by hand and against an independent reference):
1. weights[t, coin] = target position as a fraction of account value (NAV), signed (+long / -short),
   decided at the close of bar t. NaN means 0 (flat).
2. At each close the engine first marks the account (NAV = cash + sum(contracts * close)), then
   charges funding on the position held over that bar (Binance rule: payment = contracts * price *
   rate, longs pay when the rate is positive), then trades.
3. A coin is traded at a close only when its effective target weight differs from the last one it
   implemented (or on a forced re-size time when `rebalance` is set). The new contracts are
   target * NAV / close, where NAV is the account value at that close after funding and before any
   trade. The fill price is that close.
4. Fee: fee_rate * |traded contracts| * price on every fill (10 bps per side by default).
5. A coin whose bar is missing (valid=False) cannot trade; its order waits for the next real bar.
   Before listing the coin is not tradable and any weight there is ignored (and counted).
6. If the sum of |target weights| exceeds max_gross, all targets at that close are scaled down to it.
7. If NAV reaches 0 the account is dead: flat and 0 for the rest of the period.
8. The account opens at `start` (a bar open time) with `capital` in cash and immediately takes the
   targets decided at the close of the bar before `start`. It ends at the close of the last bar
   that closes on or before `end`. Positions still open are marked at that close (no exit fee).
9. Optional `stop_dd` (the paper desk's hard stop): at the first close where NAV is at or below
   (1 - stop_dd) x the highest NAV of any EARLIER close, everything is closed at that close (fees
   paid) and the account stays flat for good.

The money rules are those of kidze-opus r2 (opus/engine.py), generalised to any bar size and any
number of coins, plus rule 9.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from numba import njit

from .config import FEE_PER_SIDE, G1_DD, MAX_GROSS, START_CAPITAL
from .panel import Panel


@njit(cache=True)
def _simulate(close, valid, w, fund, force, k0, k1, cap0, fee, max_gross, stop_dd):
    n, m = close.shape
    nw = k1 - k0 + 1
    nav = np.zeros(nw + 1)
    pos = np.zeros((nw, m))
    fpaid = np.zeros((nw, m))
    gross = np.zeros(nw)
    cap_tr = 2 * m
    for k in range(k0 - 1, k1):
        changed = force[k] or k == k0 - 1
        if not changed:
            for c in range(m):
                if w[k, c] != w[k - 1, c] or ((close[k, c] != close[k, c]) != (close[k - 1, c] != close[k - 1, c])) \
                        or (valid[k, c] != valid[k - 1, c]):
                    changed = True
                    break
        if changed:
            cap_tr += m
    tr_k = np.zeros(cap_tr, np.int64)
    tr_c = np.zeros(cap_tr, np.int64)
    tr_dq = np.zeros(cap_tr)
    tr_px = np.zeros(cap_tr)
    tr_fee = np.zeros(cap_tr)
    ntr = 0
    q = np.zeros(m)
    tgt = np.zeros(m)
    eff = np.zeros(m)
    cash = cap0
    nav[0] = cap0
    blown = False
    halted_at = -1
    peak = cap0
    n_capped = 0
    n_prelist = 0
    n_deferred = 0
    for k in range(k0 - 1, k1 + 1):
        i = k - k0
        if k >= k0:
            for c in range(m):
                pos[i, c] = q[c]
            v = cash
            for c in range(m):
                if q[c] != 0.0:
                    v += q[c] * close[k, c]
            for c in range(m):
                if q[c] != 0.0 and fund[k, c] != 0.0:
                    pay = q[c] * close[k, c] * fund[k, c]
                    cash -= pay
                    v -= pay
                    fpaid[i, c] = pay
            if v <= 0.0:
                blown = True
                for j in range(i, nw):
                    nav[j + 1] = 0.0
                break
            g = 0.0
            for c in range(m):
                if q[c] != 0.0:
                    g += abs(q[c] * close[k, c])
            gross[i] = g / v
        else:
            v = cap0
        if halted_at < 0 and stop_dd > 0.0 and k >= k0 and v <= peak * (1.0 - stop_dd):
            halted_at = k
            for c in range(m):   # close everything at this close; coins without a bar close at the last price
                if q[c] != 0.0:
                    px = close[k, c]
                    f = fee * abs(q[c]) * px
                    cash += q[c] * px - f
                    tr_k[ntr] = k
                    tr_c[ntr] = c
                    tr_dq[ntr] = -q[c]
                    tr_px[ntr] = px
                    tr_fee[ntr] = f
                    ntr += 1
                    q[c] = 0.0
                tgt[c] = 0.0
        if k < k1 and halted_at < 0:
            gw = 0.0
            for c in range(m):
                px = close[k, c]
                if px != px:  # not listed
                    if w[k, c] != 0.0:
                        n_prelist += 1
                    eff[c] = 0.0
                else:
                    eff[c] = w[k, c]
                    gw += abs(w[k, c])
            if gw > max_gross:
                n_capped += 1
                s = max_gross / gw
                for c in range(m):
                    eff[c] = eff[c] * s
            for c in range(m):
                px = close[k, c]
                if px != px:
                    continue
                want = eff[c] != tgt[c] or (force[k] and (eff[c] != 0.0 or q[c] != 0.0))
                if not want:
                    continue
                if not valid[k, c]:
                    n_deferred += 1
                    continue
                newq = eff[c] * v / px
                dq = newq - q[c]
                if dq != 0.0:
                    if ntr >= cap_tr:
                        raise RuntimeError("fill buffer overflow (engine bug)")
                    f = fee * abs(dq) * px
                    cash -= dq * px + f
                    q[c] = newq
                    tr_k[ntr] = k
                    tr_c[ntr] = c
                    tr_dq[ntr] = dq
                    tr_px[ntr] = px
                    tr_fee[ntr] = f
                    ntr += 1
                tgt[c] = eff[c]
        if k >= k0:
            a = cash
            for c in range(m):
                if q[c] != 0.0:
                    a += q[c] * close[k, c]
            nav[i + 1] = a
            if v > peak:      # the peak a later close is compared with: value at this close before its trades
                peak = v
    return (nav, pos, fpaid, gross, tr_k[:ntr], tr_c[:ntr], tr_dq[:ntr], tr_px[:ntr], tr_fee[:ntr],
            n_capped, n_prelist, n_deferred, blown, halted_at)


def _ts(x) -> pd.Timestamp:
    t = pd.Timestamp(x)
    return t.tz_localize("UTC") if t.tzinfo is None else t


def align_weights(weights: pd.DataFrame | pd.Series, panel: Panel) -> pd.DataFrame:
    """Weights on the exact grid and coin columns of the panel. A sparse index is held forward until
    the next row; NaN = flat; missing coins = flat."""
    if isinstance(weights, pd.Series):
        weights = weights.to_frame()
    w = weights.reindex(columns=panel.coins)
    if not w.index.equals(panel.index):
        w = w.reindex(panel.index, method="ffill")
    return w.astype("float64").fillna(0.0)


@dataclass
class Result:
    nav: pd.Series                 # index: account open time, then every bar close time
    positions: pd.DataFrame        # contracts held over each bar (index = bar open time)
    funding_paid: pd.DataFrame     # funding paid at each bar close (+ = paid, - = received)
    gross: pd.Series               # gross exposure / NAV over each bar
    fills: pd.DataFrame            # every fill: time (bar close), coin, dq, price, fee
    close: pd.DataFrame            # closes of the window bars (for trade accounting)
    open_px: pd.Series             # close of the bar before the window, per coin
    fee_rate: float
    max_gross: float
    bar: pd.Timedelta
    counters: dict = field(default_factory=dict)
    _metrics: dict | None = None

    def metrics(self) -> dict:
        if self._metrics is None:
            from .metrics import compute_metrics

            self._metrics = compute_metrics(self)
        return self._metrics


def backtest(weights, panel: Panel, start=None, end=None, fee: float = FEE_PER_SIDE,
             capital: float = START_CAPITAL, max_gross: float = MAX_GROSS, rebalance: str | None = None,
             funding=None, scale: float = 1.0, stop_dd: float = 0.0, light: bool = False) -> Result:
    """Simulate the account over [start, end] on the panel's own grid.

    funding: None -> the panel's own charge matrix `panel.f["fund_charge"]` if present, else no funding;
             False -> no funding; an array [rows x coins] -> used as given (tests).
    scale multiplies every weight. light=True skips building the per-coin position frames (faster scans).
    """
    w = align_weights(weights, panel) * float(scale)
    idx = panel.index
    bar = panel.bar
    if start is None:
        k0 = 1
    else:
        k0 = int(idx.searchsorted(_ts(start), side="left"))
    if k0 < 1 or k0 >= len(idx):
        raise ValueError("start must leave at least one bar before it")
    if end is None:
        k1 = len(idx) - 1
    else:
        k1 = int(idx.searchsorted(_ts(end) - bar, side="right")) - 1
    if k1 < k0:
        raise ValueError("empty window")
    close = np.ascontiguousarray(panel.f["close"].to_numpy(dtype=np.float64))
    valid = np.ascontiguousarray(panel.f["valid"].to_numpy(dtype=np.bool_))
    if funding is None:
        fund = panel.f["fund_charge"].to_numpy(dtype=np.float64) if panel.has("fund_charge") else np.zeros_like(close)
    elif funding is False:
        fund = np.zeros_like(close)
    else:
        fund = np.asarray(funding, dtype=np.float64)
    fund = np.ascontiguousarray(np.nan_to_num(fund, nan=0.0))
    force = np.zeros(len(idx), dtype=np.bool_)
    if rebalance is not None:
        step = pd.Timedelta(rebalance)
        closes = idx + bar
        force = np.asarray((closes - pd.Timestamp("1970-01-01", tz="UTC")) % step == pd.Timedelta(0), dtype=np.bool_)
    out = _simulate(close, valid, np.ascontiguousarray(w.to_numpy()), fund, force, k0, k1,
                    float(capital), float(fee), float(max_gross), float(stop_dd))
    nav, pos, fpaid, gross, tk, tc, tdq, tpx, tfee, n_capped, n_prelist, n_deferred, blown, halted_at = out
    win = idx[k0:k1 + 1]
    nav_index = pd.DatetimeIndex([idx[k0]]).append(win + bar)
    coins = panel.coins
    fills = pd.DataFrame({
        "time": idx[tk] + bar, "bar": tk, "coin": [coins[c] for c in tc], "dq": tdq, "price": tpx, "fee": tfee,
    })
    return Result(
        nav=pd.Series(nav, index=nav_index, name="nav"),
        positions=pd.DataFrame(pos, index=win, columns=coins),
        funding_paid=pd.DataFrame(fpaid, index=win, columns=coins),
        gross=pd.Series(gross, index=win, name="gross"),
        fills=fills,
        close=panel.f["close"].iloc[k0:k1 + 1],
        open_px=panel.f["close"].iloc[k0 - 1],
        fee_rate=float(fee),
        max_gross=float(max_gross),
        bar=bar,
        counters={"capped_closes": int(n_capped), "prelisting_weights": int(n_prelist),
                  "deferred_orders": int(n_deferred), "blown": bool(blown), "k0": k0, "k1": k1,
                  "g1_threshold": G1_DD,
                  "halted_at": (str(idx[halted_at] + bar) if halted_at >= 0 else None)},
    )


def scale_for_dd(weights, panel: Panel, target: float = 0.20, fee: float = FEE_PER_SIDE,
                 max_gross: float = MAX_GROSS, start=None, end=None, tol: float = 2e-4,
                 rebalance: str | None = None) -> float:
    """The constant that makes the max drawdown over [start, end] equal to `target`."""
    w = align_weights(weights, panel)
    g = float(w.abs().sum(axis=1).max())
    if g <= 0:
        return 1.0
    hi = max_gross / g

    def dd(s):
        nav = backtest(w, panel, start=start, end=end, fee=fee, max_gross=max_gross, scale=s, rebalance=rebalance).nav
        return float((nav / nav.cummax() - 1.0).min())

    if dd(hi) > -target:
        return hi
    lo = 0.0
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        d = dd(mid)
        if abs(d + target) < tol:
            return mid
        if d > -target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)
