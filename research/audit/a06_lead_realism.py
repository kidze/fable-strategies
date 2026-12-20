"""AUDIT 3e/3f + hourly marks: realism of the lead book's fills and funding.

  * hourly marks: daily_to_bars + backtest on the hourly panel (the -17% drawdown claim)
  * stale closes: daily fills whose coin had NO 5m bar in the last hour of the day (fill at an old price)
  * participation: order notional at a $10k / $100k account vs the coin's quote volume in the 5 minutes
    around 00:00 UTC (hourly qvol proxy: (qvol 23:00 + qvol 00:00 hours) / 24), and exact 5m volume for the
    smallest coins it trades (load_m5)
  * minimum order: share of fills under the symbol's MIN_NOTIONAL at $2k / $10k accounts
  * funding: share of P&L from funding, top-10 coin-days of funding received (rate, side, price move that
    week), result with funding capped / removed / without the top coin-days
Run: PYTHONUTF8=1 ./.venv/Scripts/python.exe research/audit/a06_lead_realism.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import fable  # noqa: F401,E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from fable.data import load_d1x, load_h1, load_m5  # noqa: E402
from fable.engine import backtest  # noqa: E402
from fable.xs import attribution, daily_to_bars  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "audit"
pd.set_option("display.width", 250)


def min_notional():
    d = json.loads((ROOT / "data" / "meta" / "exchangeInfo.json").read_text())
    out = {}
    for s in d["symbols"]:
        for f in s["filters"]:
            if f["filterType"] == "MIN_NOTIONAL":
                out[s["symbol"][:-4].lower() if s["symbol"].endswith("USDT") else s["symbol"].lower()] = float(f["notional"])
    return out


def main():
    p = load_d1x(dev=True)
    w = pd.read_parquet(OUT / "lead_v1_weights_d1.parquet")
    res = backtest(w, p, start="2021-01-01", rebalance="1D")
    m = res.metrics()
    nav = res.nav
    used = [c for c in p.coins if (w[c] != 0).any()]

    # ---------------- hourly marks + stale closes + participation proxy
    h = load_h1(dev=True, fields=["fund_charge", "qvol"], coins=used, start="2020-12-01")
    wh = daily_to_bars(w[used], h.index)
    rh = backtest(wh, h, start="2021-01-01", rebalance="1D")
    mh = rh.metrics()
    print(f"daily marks : CAGR {m['cagr']:+.2%} maxDD {m['max_dd']:.2%} Sharpe {m['sharpe']:.2f} final {nav.iloc[-1]:,.0f}")
    print(f"hourly marks: CAGR {mh['cagr']:+.2%} maxDD {mh['max_dd']:.2%} Sharpe {mh['sharpe']:.2f} final {rh.nav.iloc[-1]:,.0f}"
          f"  (deferred {rh.counters['deferred_orders']}, fills {len(rh.fills)} vs daily {len(res.fills)})")
    f = res.fills.copy()
    f["nav"] = nav.reindex(f.time).to_numpy()       # NAV at the fill's close (after the fill; fees tiny)
    f["frac"] = (f.dq.abs() * f.price) / f["nav"]
    f["liq_rank"] = [float(p.liq_rank[c].iloc[b]) for c, b in zip(f.coin, f.bar)]
    last_hour = f.time - pd.Timedelta("1h")
    hv = h.valid
    f["stale"] = [not bool(hv[c].get(t, False)) for c, t in zip(f.coin, last_hour)]
    print(f"\nstale-close fills (no 5m bar in the day's last hour): {int(f.stale.sum())} of {len(f)}; "
          f"traded notional share {float((f.frac * f.stale).sum() / f.frac.sum()):.3%}; coins {sorted(f[f.stale].coin.unique())[:30]}")
    q23 = np.array([float(h.qvol[c].get(t, np.nan)) for c, t in zip(f.coin, last_hour)])
    q00 = np.array([float(h.qvol[c].get(t, np.nan)) for c, t in zip(f.coin, f.time)])
    f["qvol_5m_proxy"] = (np.nan_to_num(q23) + np.nan_to_num(q00)) / 24.0
    for acct in (10_000, 100_000):
        part = f.frac * acct / f.qvol_5m_proxy.replace(0, np.nan)
        f[f"part_{acct}"] = part
    rows = []
    for lab, sel in (("all fills", f.index == f.index), ("liq_rank 81-100", f.liq_rank > 80), ("liq_rank 91-100", f.liq_rank > 90)):
        g = f[sel]
        rows.append({"fills": lab, "n": len(g), "median order % NAV": g.frac.median() * 100,
                     "p95 order % NAV": g.frac.quantile(0.95) * 100,
                     "median 5m qvol $": g.qvol_5m_proxy.median(), "p05 5m qvol $": g.qvol_5m_proxy.quantile(0.05),
                     "$10k part. median": g.part_10000.median(), "$10k p99": g.part_10000.quantile(0.99),
                     "$100k part. median": g.part_100000.median(), "$100k p99": g.part_100000.quantile(0.99),
                     "$100k max": g.part_100000.max()})
    print("\nparticipation (order notional / quote volume of ONE 5-minute bar around 00:00, hourly proxy):")
    print(pd.DataFrame(rows).to_string(index=False, float_format=lambda x: f"{x:,.4g}"))
    # the 8 smallest coins by median liq rank when traded, exact 5m volume
    small = f.groupby("coin").liq_rank.median().sort_values(ascending=False).head(8).index.tolist()
    del h
    m5 = load_m5(small, fields=("open", "high", "low", "close", "qvol"))
    ex = []
    for c in small:
        g = f[f.coin == c]
        q = m5.qvol[c]
        a = q.reindex(g.time - pd.Timedelta("5min")).to_numpy()   # bar 23:55-00:00
        b = q.reindex(g.time).to_numpy()                          # bar 00:00-00:05
        v5 = (np.nan_to_num(a) + np.nan_to_num(b)) / 2
        ex.append({"coin": c, "fills": len(g), "median liq_rank": g.liq_rank.median(), "median 5m qvol $ @00:00": np.median(v5),
                   "median order $ @10k": float((g.frac * 1e4).median()), "max order $ @100k": float((g.frac * 1e5).max()),
                   "median part @100k": float(np.median(g.frac * 1e5 / np.where(v5 > 0, v5, np.nan))),
                   "max part @100k": float(np.nanmax(g.frac * 1e5 / np.where(v5 > 0, v5, np.nan)))})
    print("\nexact 5m volume, 8 smallest coins traded:")
    print(pd.DataFrame(ex).to_string(index=False, float_format=lambda x: f"{x:,.4g}"))
    del m5

    # ---------------- minimum order size
    mn = min_notional()
    f["min_notional"] = [mn.get(c, 5.0) for c in f.coin]
    for acct in (2_000, 10_000):
        o = f.frac * acct
        below = o < f.min_notional
        print(f"\naccount ${acct:,}: fills below MIN_NOTIONAL {int(below.sum())} of {len(f)} ({below.mean():.1%}); "
              f"their traded notional share {float(o[below].sum() / o.sum()):.1%}; median order ${o.median():.2f}; "
              f"median position per name ${float((res.positions.abs() * p.close.loc[res.positions.index]).replace(0, np.nan).stack().median() / nav.mean() * acct):.0f} (approx)")

    # ---------------- funding
    a = attribution(res)
    print(f"\nattribution (NAV fractions, uncompounded): price {a['price']:+.3f} funding {a['funding']:+.3f} fees {-a['fees']:+.3f}; "
          f"long leg {a['long']:+.3f} short leg {a['short']:+.3f}; funding $ received {-m['funding_paid']:,.0f}, fees $ {m['fees_paid']:,.0f}, "
          f"final-initial ${nav.iloc[-1] - nav.iloc[0]:,.0f}")
    fp = res.funding_paid
    navs = pd.Series(nav.iloc[:-1].to_numpy(), index=fp.index)
    fr = (-fp).div(navs, axis=0)
    st = fr.stack()
    st = st[st != 0]
    top = st.sort_values(ascending=False).head(10)
    rows = []
    for (t, c), v in top.items():
        i = p.index.get_loc(t)
        pos = res.positions[c].loc[t]
        rows.append({"day": t.date(), "coin": c, "side": "long" if pos > 0 else "short", "weight %": float(pos * p.close[c].iloc[i] / navs.loc[t] * 100),
                     "rate that day %": float(p.fund_charge[c].iloc[i] * 100), "funding recvd % NAV": v * 100,
                     "px move d-3..d+4 %": float((p.close[c].iloc[min(i + 4, len(p) - 1)] / p.close[c].iloc[i - 3] - 1) * 100),
                     "price P&L that week % NAV": float(((res.positions[c] * (p.close[c].loc[fp.index] - p.close[c].shift(1).loc[fp.index])).loc[p.index[i - 3]:p.index[min(i + 4, len(p) - 1)]] / navs).sum() * 100)})
    print("\ntop 10 coin-days by funding received:")
    print(pd.DataFrame(rows).to_string(index=False, float_format=lambda x: f"{x:,.3f}"))
    tot = float(st[st > 0].sum())
    print(f"funding received concentration: top 10 coin-days {top.sum() / a['funding']:.1%} of net funding, top 100 "
          f"{st.sort_values(ascending=False).head(100).sum() / a['funding']:.1%}, top 1% of coin-days "
          f"{st.sort_values(ascending=False).head(max(1, len(st) // 100)).sum() / a['funding']:.1%}  (net funding {a['funding']:+.3f}, gross received {tot:+.3f})")
    by_year = fr.sum(axis=1).groupby(fr.index.year).sum()
    print("funding by year (NAV frac):", {int(k): round(float(v), 4) for k, v in by_year.items()})
    fc = p.fund_charge.to_numpy(dtype=float)
    for cap in (0.003, 0.001):
        r2 = backtest(w, p, start="2021-01-01", rebalance="1D", funding=np.clip(np.nan_to_num(fc), -cap, cap)).metrics()
        print(f"funding capped at +-{cap:.1%}/day: CAGR {r2['cagr']:+.2%} maxDD {r2['max_dd']:.2%} Sharpe {r2['sharpe']:.2f}")
    r0 = backtest(w, p, start="2021-01-01", rebalance="1D", funding=False).metrics()
    print(f"no funding at all          : CAGR {r0['cagr']:+.2%} maxDD {r0['max_dd']:.2%} Sharpe {r0['sharpe']:.2f}")
    # drop the 10 top coin-days' funding
    fz = np.nan_to_num(fc).copy()
    for (t, c), _ in top.items():
        fz[p.index.get_loc(t), p.coins.index(c)] = 0.0
    r1 = backtest(w, p, start="2021-01-01", rebalance="1D", funding=fz).metrics()
    print(f"without top-10 funding days: CAGR {r1['cagr']:+.2%} maxDD {r1['max_dd']:.2%}")
    f.to_parquet(OUT / "a06_fills_annotated.parquet")


if __name__ == "__main__":
    main()
