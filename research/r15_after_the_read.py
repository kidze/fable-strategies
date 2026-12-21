"""r15 — AFTER the sealed year was read (post-hoc, nothing here is a new test):

1. The pass rule applied to every calendar year of the frozen PRIMARY as if that year were the sealed one
   (a fresh account on 1 Jan, hourly marks). Shows how each line behaves on a single ordinary year.
2. The three parts of the score traded alone, year by year, sealed year included: which engine paid.
3. Market context of the sealed year: the alt market, the book's link to it.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fable  # noqa: F401,E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from fable.checks import load_strategy  # noqa: E402
from fable.config import H, REPO  # noqa: E402
from fable.data import load_d1x, load_h1  # noqa: E402
from fable.engine import align_weights, backtest  # noqa: E402
from fable.xs import attribution, combo, daily_to_bars, slots, tranche, trimmed_cagr, universe, xrank  # noqa: E402

OUT = REPO / "results" / "holdout"
pd.set_option("display.width", 250)
YEARS = [("2021", "2021-01-01", "2022-01-01"), ("2022", "2022-01-01", "2023-01-01"), ("2023", "2023-01-01", "2024-01-01"),
         ("2024", "2024-01-01", "2025-01-01"), ("2025", "2025-01-01", str(H.date())), ("sealed", str(H.date()), None)]


def one(w, ph, s, e, reb="1D"):
    res = backtest(w, ph, start=s, end=e, rebalance=reb)
    m = res.metrics()
    a = attribution(res)
    r2 = backtest(w, ph, start=s, end=e, rebalance=reb, fee=0.002).metrics()
    nf = backtest(w, ph, start=s, end=e, rebalance=reb, funding=False).metrics()
    by = a["by_coin"]
    return {"return": m["total_return"], "sharpe": m["sharpe"], "max_dd": m["max_dd"], "ret_2x_fees": r2["total_return"],
            "cagr_ex5": trimmed_cagr(res, a, 5), "ret_no_funding": nf["total_return"], "price": a["price"], "funding": a["funding"],
            "top5": float(by.tail(5).sum()), "bot5": float(by.head(5).sum()), "pct_up": a["pct_coins_up"]}


def main():
    pday = load_d1x(dev=False)
    ph = load_h1(dev=False, fields=["fund_charge"])
    mod = load_strategy(REPO / "strategies" / "lead_flow_v1.py")
    wd = align_weights(mod.make_weights(pday), pday)
    w = daily_to_bars(wd, ph.index, "1h")
    rows = []
    for name, s, e in YEARS:
        r = one(w, ph, s, e)
        r["year"] = name
        r["L1"] = r["return"] > 0; r["L2"] = r["sharpe"] >= 0.5; r["L3"] = r["max_dd"] >= -0.25
        r["L4"] = r["ret_2x_fees"] > 0; r["L5"] = r["cagr_ex5"] > 0
        r["PASS"] = all(r[k] for k in ("L1", "L2", "L3", "L4", "L5"))
        rows.append(r)
    T = pd.DataFrame(rows).set_index("year")
    print("1. PRIMARY: the pass rule on each year alone (fresh account, hourly marks, size 1.0)")
    print(T[["return", "sharpe", "max_dd", "ret_2x_fees", "cagr_ex5", "ret_no_funding", "price", "funding", "top5", "bot5", "pct_up",
             "L1", "L2", "L3", "L4", "L5", "PASS"]].round(3).to_string())
    T.to_csv(OUT / "r15_pass_rule_by_year.csv")

    # 2. the parts of the score alone (same universe, 30 a side, 7 tranches)
    u = universe(pday, 100, 30)
    imb = 2 * pday.tbq / pday.qvol.replace(0, np.nan) - 1
    lvl = imb.rolling(30, min_periods=15).mean()
    abn = lvl - imb.rolling(180, min_periods=60).mean()
    fc = pday.fund_cum.ffill()
    carry = -(fc - fc.shift(7)) / 7
    books = {"flow level (30d)": xrank(lvl, u), "flow rise (30d vs 180d)": xrank(abn, u), "low funding (7d)": xrank(carry, u),
             "flow level + rise": combo([xrank(lvl, u), xrank(abn, u)]),
             "all three (= PRIMARY)": combo([xrank(lvl, u), xrank(abn, u), xrank(carry, u)])}
    rows = []
    for bn, sc in books.items():
        wb = daily_to_bars(align_weights(tranche(slots(sc, k=30), 7), pday), ph.index, "1h")
        r = {"book": bn}
        for name, s, e in YEARS:
            res = backtest(wb, ph, start=s, end=e, rebalance="1D")
            m = res.metrics()
            a = attribution(res)
            r[name] = m["total_return"]
            if name == "sealed":
                r["sealed_sharpe"] = m["sharpe"]; r["sealed_dd"] = m["max_dd"]; r["sealed_price"] = a["price"]; r["sealed_funding"] = a["funding"]
                r["sealed_ex5"] = trimmed_cagr(res, a, 5)
        rows.append(r)
    P = pd.DataFrame(rows).set_index("book")
    print("\n2. the parts of the score traded alone (post-hoc reading, not a test)")
    print(P.round(3).to_string())
    P.to_csv(OUT / "r15_parts_by_year.csv")

    # 3. market context in the sealed year
    c = pday.close
    ret = c.pct_change().where(u.shift(1, fill_value=False))
    ew = ret.mean(axis=1)
    seal = ew.index >= H
    nav = (1 + ew[seal].fillna(0)).cumprod()
    res = backtest(w, ph, start=str(H.date()), rebalance="1D")
    bd = res.nav.resample("1D").last().pct_change().dropna()
    btc = c["btc"].pct_change()
    # same calendar day (an earlier version of this script matched the book's day with the market's day before: wrong)
    j = pd.concat([bd.rename("book"), ew.reindex(bd.index).rename("alts"), btc.reindex(bd.index).rename("btc")], axis=1).dropna()
    print("\n3. sealed year: equal-weight top-100 perps", f"{nav.iloc[-1] - 1:+.1%}", "| worst fall", f"{(nav / nav.cummax() - 1).min():+.1%}",
          "| BTC", f"{c['btc'][seal].iloc[-1] / c['btc'][seal].iloc[0] - 1:+.1%}")
    print("   book vs alts: correlation", round(j.book.corr(j.alts), 2), "beta", round(np.cov(j.book, j.alts)[0, 1] / j.alts.var(), 3),
          "| vs BTC: correlation", round(j.book.corr(j.btc), 2))
    worst = j.alts.nsmallest(max(1, len(j) // 20)).index
    best = j.alts.nlargest(max(1, len(j) // 20)).index
    print("   book on the alt market's worst 5% days:", f"{j.book[worst].mean():+.2%} a day", "| best 5% days:", f"{j.book[best].mean():+.2%} a day")
    med = c.pct_change(365).where(u).loc[c.index[-1]].median()
    print("   median top-100 coin over the last 365 days:", f"{med:+.1%}")


if __name__ == "__main__":
    main()
