"""Proof 1 and 2 of the money rules: trades computed BY HAND, and the engine against an independent
reference calculator on random accounts. Run: python tests/test_engine.py  (or pytest).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fable  # noqa: F401,E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from fable.engine import backtest  # noqa: E402
from fable.panel import Panel  # noqa: E402
from fable.reference import reference_nav  # noqa: E402


def mk(closes: dict, bar="5min", valid=None):
    n = len(next(iter(closes.values())))
    idx = pd.date_range("2024-01-01", periods=n, freq=bar, tz="UTC")
    c = pd.DataFrame(closes, index=idx, dtype="float64")
    v = pd.DataFrame(True, index=idx, columns=c.columns) if valid is None else pd.DataFrame(valid, index=idx)
    v = v & c.notna()
    return Panel({"open": c, "high": c, "low": c, "close": c, "volume": c * 0 + 1.0, "valid": v}, bar)


def W(panel, rows: dict):
    w = pd.DataFrame(np.nan, index=panel.index, columns=panel.coins)
    for i, vals in rows.items():
        for coin, x in vals.items():
            w.iloc[i:, w.columns.get_loc(coin)] = x
    return w


def near(a, b, tol=1e-9):
    assert abs(a - b) <= tol * max(1.0, abs(b)), f"{a!r} != {b!r}"


def test_long_win_by_hand():
    p = mk({"a": [100, 100, 110, 121]})
    r = backtest(W(p, {0: {"a": 1.0}, 2: {"a": 0.0}}), p, start=p.index[1], funding=False)
    # open: buy 1,000 contracts at 100, fee 100 -> cash -100
    near(r.nav.iloc[0], 100_000.0)
    near(r.nav.iloc[1], 99_900.0)            # close 100: -100 + 1,000 x 100
    near(r.nav.iloc[2], 109_790.0)           # close 110: value 109,900, sell fee 110
    near(r.nav.iloc[3], 109_790.0)           # flat afterwards
    near(r.fills["fee"].sum(), 210.0)
    m = r.metrics()
    near(m["reconcile_err"], 0.0, 1e-6)
    assert m["n_trades"] == 1 and m["win_rate"] == 1.0


def test_short_win_by_hand():
    p = mk({"a": [100, 100, 90, 99]})
    r = backtest(W(p, {0: {"a": -0.5}, 2: {"a": 0.0}}), p, start=p.index[1], funding=False)
    # short 500 contracts at 100 (fee 50); cover at 90 (fee 45): profit 500 x 10 - 95 = 4,905
    near(r.nav.iloc[1], 99_950.0)
    near(r.nav.iloc[2], 104_905.0)
    near(r.nav.iloc[3], 104_905.0)
    # NOT the wrong formula entry/exit - 1 (= +11.1% of 50,000 = 5,555)
    assert abs(r.nav.iloc[3] - (100_000 + 5_555.56 - 95)) > 500


def test_short_loss_by_hand():
    p = mk({"a": [100, 100, 120, 120]})
    r = backtest(W(p, {0: {"a": -0.5}, 2: {"a": 0.0}}), p, start=p.index[1], funding=False)
    # short 500 at 100 (fee 50); cover at 120 (fee 60): loss 500 x 20 + 110 = 10,110
    near(r.nav.iloc[2], 89_890.0)


def test_open_at_end_is_marked_without_exit_fee():
    p = mk({"a": [100, 105, 95]})
    r = backtest(W(p, {0: {"a": 1.0}}), p, start=p.index[1], funding=False)
    near(r.nav.iloc[-1], -100.0 + 1_000 * 95.0)      # 94,900
    assert bool(r.metrics()["n_trades"] == 1)


def test_funding_long_pays_short_receives():
    p = mk({"a": [100, 100, 110, 110], "b": [100, 100, 90, 90]})
    fund = np.zeros((4, 2))
    fund[2, 0] = 0.0001   # settlement inside/at the close of bar 2
    fund[2, 1] = 0.0001
    r = backtest(W(p, {0: {"a": 0.5, "b": -0.5}}), p, start=p.index[1], funding=fund)
    # a: long 500 contracts, pays 500 x 110 x 0.0001 = 5.5 ; b: short 500, receives 500 x 90 x 0.0001 = 4.5
    near(r.funding_paid["a"].iloc[1], 5.5)
    near(r.funding_paid["b"].iloc[1], -4.5)
    cash0 = 100_000 - 50_000 - 50 + 50_000 - 50
    near(r.nav.iloc[2], cash0 + 500 * 110 - 500 * 90 - 5.5 + 4.5)


def test_resize_uses_nav_after_funding_before_trade():
    p = mk({"a": [100, 100, 110, 110]})
    fund = np.zeros((4, 1))
    fund[2, 0] = 0.0001
    r = backtest(W(p, {0: {"a": 1.0}, 2: {"a": 0.5}}), p, start=p.index[1], funding=fund)
    v = -100 + 1_000 * 110 - 11.0                      # 109,889 after funding
    newq = 0.5 * v / 110
    fee = 0.001 * abs(newq - 1_000) * 110
    near(r.positions["a"].iloc[2], newq)
    near(r.nav.iloc[2], v - fee)


def test_unchanged_weight_holds_contracts():
    p = mk({"a": [100, 100, 150, 200]})
    r = backtest(W(p, {0: {"a": 0.5}}), p, start=p.index[1], funding=False)
    assert len(r.fills) == 1                           # exposure drifts, no re-trade
    near(r.positions["a"].iloc[2], 500.0)


def test_rebalance_forces_resize():
    p = mk({"a": [100, 100, 150, 200]}, bar="1h")
    r = backtest(W(p, {0: {"a": 0.5}}), p, start=p.index[1], funding=False, rebalance="2h")
    # closes at 01:00, 02:00, 03:00, 04:00 ; forced re-size on closes that are multiples of 2h
    assert len(r.fills) >= 2


def test_gross_cap_scales_all_targets():
    p = mk({"a": [100, 100, 100], "b": [50, 50, 50]})
    r = backtest(W(p, {0: {"a": 4.0, "b": -4.0}}), p, start=p.index[1], funding=False, max_gross=5.0)
    near(r.positions["a"].iloc[0], 2.5 * 100_000 / 100)
    near(r.positions["b"].iloc[0], -2.5 * 100_000 / 50)


def test_missing_bar_defers_order():
    valid = {"a": [True, True, False, True, True]}
    p = mk({"a": [100, 100, 100, 104, 104]}, valid=valid)
    r = backtest(W(p, {2: {"a": 1.0}}), p, start=p.index[1], funding=False)
    assert r.fills["price"].iloc[0] == 104.0           # waited for the next real bar
    assert r.counters["deferred_orders"] == 1


def test_prelisting_weight_ignored():
    p = mk({"a": [100, 100, 100, 100], "b": [np.nan, np.nan, 10, 11]})
    r = backtest(W(p, {0: {"a": 0.5, "b": 0.5}}), p, start=p.index[1], funding=False)
    assert r.counters["prelisting_weights"] >= 1
    near(r.positions["b"].iloc[2], 0.5 * r.nav.iloc[2] / 10, 1e-3)   # bought at its first close


def test_hard_stop_closes_for_good():
    p = mk({"a": [100, 100, 80, 64, 100, 150]})
    r = backtest(W(p, {0: {"a": 1.0}}), p, start=p.index[1], funding=False, stop_dd=0.35)
    # 100,000 -> close 80: 79,900 (-20.1%) -> close 64: 63,900 (-36.1%) => closed there, fee 64
    near(r.nav.iloc[3], 63_900 - 64.0)
    near(r.nav.iloc[-1], 63_900 - 64.0)
    assert r.counters["halted_at"] is not None
    assert (r.positions.iloc[3:] == 0).all().all()


def test_engine_equals_reference_on_random_accounts():
    rng = np.random.default_rng(7)
    for trial in range(40):
        n, m = 300, 4
        steps = rng.normal(0, 0.01, (n, m))
        close = 100 * np.exp(np.cumsum(steps, axis=0))
        list_at = rng.integers(0, 40, m)
        list_at[0] = 0
        for c in range(m):
            close[: list_at[c], c] = np.nan
        valid = rng.random((n, m)) > 0.03
        valid &= ~np.isnan(close)
        # a missing bar is flat at the previous close (as the data loader builds it)
        for c in range(m):
            for k in range(1, n):
                if not valid[k, c] and not np.isnan(close[k - 1, c]):
                    close[k, c] = close[k - 1, c]
        w = np.round(rng.normal(0, 0.8, (n, m)), 1)
        hold = rng.random((n, m)) < 0.8
        for k in range(1, n):
            w[k] = np.where(hold[k], w[k - 1], w[k])
        fund = np.where(rng.random((n, m)) < 0.02, rng.normal(0, 3e-4, (n, m)), 0.0)
        idx = pd.date_range("2024-01-01", periods=n, freq="5min", tz="UTC")
        cols = [f"c{j}" for j in range(m)]
        cdf = pd.DataFrame(close, index=idx, columns=cols)
        p = Panel({"open": cdf, "high": cdf, "low": cdf, "close": cdf, "volume": cdf * 0 + 1,
                   "valid": pd.DataFrame(valid, index=idx, columns=cols)}, "5min")
        reb = None if trial % 2 == 0 else "1h"
        mg = 5.0 if trial % 3 else 1.5
        k0 = 45
        r = backtest(pd.DataFrame(w, index=idx, columns=cols), p, start=idx[k0], funding=fund, rebalance=reb, max_gross=mg)
        force = [False] * n
        if reb:
            closes = idx + pd.Timedelta("5min")
            force = list((closes - pd.Timestamp("1970-01-01", tz="UTC")) % pd.Timedelta(reb) == pd.Timedelta(0))
        ref = reference_nav(close.tolist(), valid.tolist(), w.tolist(), fund.tolist(), force, k0, n - 1,
                            100_000.0, 0.001, mg)
        got = r.nav.to_numpy()
        assert len(ref) == len(got)
        err = np.max(np.abs(np.array(ref) - got) / np.maximum(1.0, np.abs(np.array(ref))))
        assert err < 1e-9, f"trial {trial}: engine vs reference differ by {err}"


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for f in fns:
        f()
        print("PASS", f.__name__)
    print(f"ALL {len(fns)} PASS")
