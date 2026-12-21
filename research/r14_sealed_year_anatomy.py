"""r14 — AFTER the sealed year was read: where the PRIMARY's money came from, year by year and coin by coin.

Post-hoc reading of the frozen book (nothing is re-tuned here). Uses the full (unsealed) panels.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fable  # noqa: F401,E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from fable.checks import load_strategy  # noqa: E402
from fable.config import REPO  # noqa: E402
from fable.data import load_d1x, load_h1  # noqa: E402
from fable.engine import align_weights, backtest  # noqa: E402
from fable.xs import daily_to_bars  # noqa: E402

OUT = REPO / "results" / "holdout"
pd.set_option("display.width", 250)


def parts(res):
    pos, px = res.positions, res.close
    prev = px.shift(1)
    prev.iloc[0] = res.open_px
    nav0 = res.nav.iloc[:-1].to_numpy()
    price = (pos * (px - prev)).fillna(0.0).div(nav0, axis=0)
    fund = (-res.funding_paid).div(nav0, axis=0)
    return price, fund, pos, px, nav0


def main():
    pday = load_d1x(dev=False)
    ph = load_h1(dev=False, fields=["fund_charge"])
    mod = load_strategy(REPO / "strategies" / "lead_flow_v1.py")
    wd = align_weights(mod.make_weights(pday), pday)
    w = daily_to_bars(wd, ph.index, "1h")
    res = backtest(w, ph, start="2021-01-01", rebalance="1D")
    price, fund, pos, px, nav0 = parts(res)
    tot = price + fund
    yr = tot.index.year
    rows = []
    navd = res.nav
    for y in sorted(set(yr)):
        m = yr == y
        by = tot[m].sum().sort_values()
        long_ = tot[m].where(pos[m] > 0, 0.0).sum().sum()
        short_ = tot[m].where(pos[m] < 0, 0.0).sum().sum()
        fl = fund[m].where(pos[m] > 0, 0.0).sum().sum()
        fs = fund[m].where(pos[m] < 0, 0.0).sum().sum()
        n = navd[navd.index.year == y]
        rows.append({"year": y, "return": n.iloc[-1] / n.iloc[0] - 1, "price": price[m].sum().sum(), "funding": fund[m].sum().sum(),
                     "fund_long": fl, "fund_short": fs, "long": long_, "short": short_, "top1": by.iloc[-1], "top5": by.tail(5).sum(),
                     "bot5": by.head(5).sum(), "total": by.sum(), "ex_top5": by.sum() - by.tail(5).sum(),
                     "ex_top5_bot5": by.sum() - by.tail(5).sum() - by.head(5).sum(),
                     "n_coins": int((pos[m] != 0).any().sum()), "pct_up": float((by[(pos[m] != 0).any()] > 0).mean()),
                     "best": ",".join(by.tail(5).index[::-1])})
    T = pd.DataFrame(rows).set_index("year")
    print("PRIMARY by calendar year (NAV fractions; fees not included in price/funding)")
    print(T.round(3).to_string())
    T.to_csv(OUT / "r14_primary_by_year.csv")

    # sealed year, coin by coin
    m = tot.index >= pd.Timestamp("2025-12-20", tz="UTC")
    by = pd.DataFrame({"total": tot[m].sum(), "price": price[m].sum(), "funding": fund[m].sum(),
                       "days_long": (pos[m] > 0).sum() / 24.0, "days_short": (pos[m] < 0).sum() / 24.0,
                       "avg_w": (pos[m] * px[m]).div(nav0[m], axis=0).where(pos[m] != 0).mean()})
    by = by[(by.days_long + by.days_short) > 0].sort_values("total")
    fc = ph.f["fund_charge"].loc[tot.index[m]]
    held = pos[m] != 0
    by["fund_rate_per_day_while_held"] = (fc.where(held).sum() / (held.sum() / 24.0)).reindex(by.index)
    c0 = px[m]
    by["price_move_first_to_last_held"] = [(c0[c][held[c]].iloc[-1] / c0[c][held[c]].iloc[0] - 1) if held[c].any() else np.nan for c in by.index]
    print("\nsealed year, 12 best coins"); print(by.tail(12).iloc[::-1].round(4).to_string())
    print("\nsealed year, 12 worst coins"); print(by.head(12).round(4).to_string())
    by.to_csv(OUT / "r14_primary_by_coin_sealed.csv")
    s = by["total"].sort_values(ascending=False)
    cum = s.cumsum()
    print("\nsealed-year total", round(s.sum(), 3), "| cumulative from the best coin:", {k: round(cum.iloc[k - 1], 3) for k in (1, 2, 3, 5, 10, 20, 50, 100, len(s))})
    print("funding by side in the sealed year: longs", round(fund[m].where(pos[m] > 0, 0).sum().sum(), 3), "shorts", round(fund[m].where(pos[m] < 0, 0).sum().sum(), 3))
    # how extreme is funding: share of funding income from coin-days with |rate| > 1% a day
    fd = fund[m].resample("1D").sum()
    rate_d = fc.resample("1D").sum()
    big = rate_d.abs() > 0.01
    print("funding income from coin-days with funding beyond 1% a day:", round(fd.where(big, 0).sum().sum(), 3), "of", round(fd.sum().sum(), 3),
          "| beyond 0.3% a day:", round(fd.where(rate_d.abs() > 0.003, 0).sum().sum(), 3))
    # monthly path of price vs funding in the sealed year
    mm = pd.DataFrame({"price": price[m].sum(axis=1), "funding": fund[m].sum(axis=1)}).resample("MS").sum()
    print("\nsealed year by month (NAV fractions)"); print(mm.round(3).T.to_string())


if __name__ == "__main__":
    main()
