"""AUDIT 3b: what the lead book does with coins that stop trading.

Two kinds of death in the panel:
  * archive stops -> close flat-filled, valid=False forever (engine cannot trade: the position freezes)
  * "zombie" bars -> Binance keeps publishing 5m klines with ZERO trades at a frozen price; the panel marks
    them valid=True, so the engine trades and marks the coin at that frozen price.
For every coin whose last real trade (trades > 0) is before 2025-12-12, report the book around the end.
Also: total fills / fees / P&L on zero-trade bars, frozen positions, and the Feb-2022 archive hole.
Run: PYTHONUTF8=1 ./.venv/Scripts/python.exe research/audit/a04_dead_coins.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import fable  # noqa: F401,E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from fable.data import load_d1x  # noqa: E402
from fable.engine import backtest  # noqa: E402

OUT = Path(__file__).resolve().parents[2] / "results" / "audit"
pd.set_option("display.width", 250)


def main():
    p = load_d1x(dev=True)
    w = pd.read_parquet(OUT / "lead_v1_weights_d1.parquet")
    res = backtest(w, p, start="2021-01-01", rebalance="1D")
    pos, nav = res.positions, res.nav
    k0 = res.counters["k0"]
    nav_start = pd.Series(nav.iloc[:-1].to_numpy(), index=pos.index)      # NAV at the start of each bar
    px = p.close.loc[pos.index]
    prev = p.close.shift(1).loc[pos.index]
    pnl = (pos * (px - prev)).fillna(0.0) - res.funding_paid             # $ per bar per coin, before fees
    pnl_frac = pnl.div(nav_start, axis=0)
    real = p.trades > 0
    zombie = p.valid & ~real
    f = res.fills.copy()
    f["zombie"] = [bool(zombie[c].iloc[b]) for c, b in zip(f.coin, f.bar)]
    print(f"fills on zero-trade (zombie) bars: {int(f.zombie.sum())} of {len(f)}; their fees "
          f"${f.loc[f.zombie, 'fee'].sum():,.0f} of ${f.fee.sum():,.0f}")
    zb = zombie.loc[pos.index]
    held_z = (pos != 0) & zb
    print(f"coin-days held on zombie bars: {int(held_z.sum().sum())}; P&L on them (NAV fraction) "
          f"{float(pnl_frac.where(held_z, 0).sum().sum()):+.5f}")
    print("zombie fills by coin:", f[f.zombie].groupby("coin").size().sort_values(ascending=False).to_dict())

    rows = []
    last_real_all = {}
    for c in p.coins:
        r = real[c].to_numpy()
        if not r.any():
            continue
        lr = int(len(r) - 1 - np.argmax(r[::-1]))
        last_real_all[c] = lr
        if p.index[lr] >= pd.Timestamp("2025-12-12", tz="UTC"):
            continue
        t_last = p.index[lr]
        if t_last < pos.index[0]:
            continue
        win = pos.index[(pos.index > t_last - pd.Timedelta(days=10)) & (pos.index <= t_last + pd.Timedelta(days=1))]
        held_last = pos[c].loc[win]
        if not (held_last != 0).any() and not (pos[c].loc[pos.index > t_last] != 0).any():
            continue
        after = pos[c].loc[pos.index > t_last]
        wt_last = float((pos[c].get(t_last, 0.0) * p.close[c].iloc[lr]) / nav_start.get(t_last, np.nan))
        rows.append({
            "coin": c, "last_real_day": t_last.date(), "close_last": float(p.close[c].iloc[lr]),
            "close_10d_before": float(p.close[c].iloc[lr - 10]),
            "side_last_day": "long" if pos[c].get(t_last, 0) > 0 else "short" if pos[c].get(t_last, 0) < 0 else "flat",
            "weight_last_day": wt_last,
            "pnl_last10d_navfrac": float(pnl_frac[c].loc[win].sum()),
            "days_held_after": int((after != 0).sum()),
            "fills_after": int(((f.coin == c) & (f.time > t_last + p.bar)).sum()),
            "valid_after": "zombie(valid)" if bool(p.valid[c].iloc[lr + 1:].any()) else "gone(valid=False)",
            "pnl_after_navfrac": float(pnl_frac[c].loc[pos.index > t_last].sum()),
        })
    d = pd.DataFrame(rows).sort_values("last_real_day")
    d.to_csv(OUT / "a04_dead_coins.csv", index=False)
    print(f"\ncoins that died while (or soon after) the book held them: {len(d)}")
    print(d.to_string(index=False))
    print(f"\nsum of last-10-day P&L of dying coins (NAV fraction, uncompounded): {d.pnl_last10d_navfrac.sum():+.4f}")

    # frozen positions at the end of the test (coins with valid=False on the last bar)
    last = pos.iloc[-1]
    fr = last[(last != 0) & ~p.valid.iloc[-1]]
    print("\npositions frozen (valid=False) at the end of dev:", {c: float(v * p.close[c].iloc[-1] / nav.iloc[-1]) for c, v in fr.items()})

    # event studies
    for c, a, b in (("luna", "2022-05-05", "2022-05-16"), ("ftt", "2022-11-01", "2022-11-25"),
                    ("srm", "2022-11-01", "2022-12-31")):
        sl = slice(a, b)
        t = pd.DataFrame({"w": w[c].loc[sl], "contracts": pos[c].reindex(p.index).loc[sl], "close": p.close[c].loc[sl],
                          "valid": p.valid[c].loc[sl], "trades": p.trades[c].loc[sl], "qvol": p.qvol[c].loc[sl],
                          "liq_rank": p.liq_rank[c].loc[sl], "fund": p.fund_charge[c].loc[sl],
                          "pnl_navfrac": pnl_frac[c].reindex(p.index).loc[sl]})
        print(f"\n--- {c} {a}..{b}")
        print(t.to_string())

    # Feb-2022 archive hole: coins missing 2022-02-26..28 that the book held
    hole = pd.date_range("2022-02-26", "2022-02-28", tz="UTC")
    miss = (~p.valid.loc[hole]).all() & p.listed.loc[hole].all() & p.valid.loc["2022-03-01"]
    cs = list(miss[miss].index)
    held = pos.loc[hole, cs]
    hc = [c for c in cs if (held[c] != 0).any()]
    print(f"\nFeb-2022 hole: {len(cs)} coins with no archive bars 02-26..02-28 but trading before/after; book held {len(hc)}")
    gross_hole = float((held[hc].abs() * p.close.loc[hole, hc]).iloc[0].sum() / nav_start.loc[hole[0]])
    print(f"  gross exposure frozen in them: {gross_hole:.2%} of NAV; P&L landing on 03-01 from them: "
          f"{float(pnl_frac.loc['2022-03-01', hc].sum()):+.4%}")
    print(f"  deferred orders total (engine counter): {res.counters['deferred_orders']}")


if __name__ == "__main__":
    main()
