"""AUDIT 1: independent account calculator vs fable.engine.backtest on the lead strategy (daily, dev).

Written from the stated rules only (GUIDE + engine docstring); shares no code with fable.engine /
fable.reference. Plain Python loops over dicts.
Run: PYTHONUTF8=1 ./.venv/Scripts/python.exe research/audit/a01_account_check.py
"""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import fable  # noqa: F401,E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from fable.data import load_d1x  # noqa: E402
from fable.engine import backtest  # noqa: E402
from fable.checks import load_strategy  # noqa: E402

OUT = Path(__file__).resolve().parents[2] / "results" / "audit"
OUT.mkdir(parents=True, exist_ok=True)


def my_account(times, close, valid, fund, weights, start_i, capital=100_000.0, fee=0.001, cap=5.0,
               daily_resize=True):
    """times: list of bar open times; close/valid/fund/weights: dict coin -> list. Returns marks list
    (first = capital at the open of bar start_i), plus a log of fills and funding."""
    coins = list(close)
    held = {c: 0.0 for c in coins}         # contracts
    last_target = {c: 0.0 for c in coins}  # last implemented target weight
    money = capital                        # cash (USDT), including proceeds of shorts
    marks = [capital]
    fills = []
    fund_log = []
    end_i = len(times) - 1
    for i in range(start_i - 1, end_i + 1):
        if i >= start_i:
            # 1) mark at the close of bar i
            equity = money + sum(held[c] * close[c][i] for c in coins if held[c] != 0.0)
            # 2) funding on the position held over bar i
            for c in coins:
                r = fund[c][i]
                if held[c] != 0.0 and r == r and r != 0.0:
                    amt = held[c] * close[c][i] * r   # long & positive rate -> pays
                    money -= amt
                    equity -= amt
                    fund_log.append((i, c, amt))
            if equity <= 0:
                raise RuntimeError("blown")
        else:
            equity = capital
        # 3) trade at the close of bar i (targets decided at that close), unless last bar
        if i < end_i:
            tgt = {}
            for c in coins:
                x = weights[c][i]
                x = 0.0 if (x != x) else x
                if close[c][i] != close[c][i]:   # not listed
                    x = 0.0
                tgt[c] = x
            g = 0.0
            for c in coins:
                g += abs(tgt[c])
            if g > cap:
                for c in coins:
                    tgt[c] = tgt[c] * cap / g
            forced = daily_resize  # daily bars: every close is a 00:00 UTC close
            for c in coins:
                px = close[c][i]
                if px != px:
                    continue
                need = (tgt[c] != last_target[c]) or (forced and (tgt[c] != 0.0 or held[c] != 0.0))
                if not need:
                    continue
                if not valid[c][i]:
                    continue        # order waits for a real bar
                q_new = tgt[c] * equity / px
                d = q_new - held[c]
                if d != 0.0:
                    f = fee * abs(d) * px
                    money -= d * px
                    money -= f
                    fills.append((i, c, d, px, f))
                    held[c] = q_new
                last_target[c] = tgt[c]
        if i >= start_i:
            marks.append(money + sum(held[c] * close[c][i] for c in coins if held[c] != 0.0))
    return marks, fills, fund_log


def main():
    p = load_d1x(dev=True)
    mod = load_strategy("strategies/lead_flow_v1.py")
    w = mod.make_weights(p).reindex(index=p.index, columns=p.coins)
    w.to_parquet(OUT / "lead_v1_weights_d1.parquet")
    res = backtest(w, p, start="2021-01-01", rebalance="1D")
    used = [c for c in p.coins if (w[c].fillna(0) != 0).any()]
    print("coins with any weight:", len(used))
    times = list(p.index)
    cl = {c: p.close[c].tolist() for c in used}
    va = {c: [bool(x) for x in p.valid[c].tolist()] for c in used}
    fu = {c: p.fund_charge[c].tolist() for c in used}
    ww = {c: w[c].tolist() for c in used}
    # gross cap must use ALL coins; check no unused coin carries weight -> trivially (used covers all non-zero)
    k0 = int(p.index.searchsorted(pd.Timestamp("2021-01-01", tz="UTC")))
    marks, fills, flog = my_account(times, cl, va, fu, ww, k0)
    eng = res.nav.to_numpy()
    mine = np.array(marks)
    print("lengths", len(eng), len(mine))
    rel = np.abs(eng - mine) / np.abs(mine)
    print(f"max rel diff NAV: {rel.max():.3e} at {res.nav.index[int(rel.argmax())]}")
    print(f"final engine {eng[-1]:,.4f} mine {mine[-1]:,.4f}")
    print("n fills engine", len(res.fills), "mine", len(fills))
    fe = res.fills
    fm = pd.DataFrame(fills, columns=["bar", "coin", "dq", "price", "fee"])
    mg = fe.merge(fm, on=["bar", "coin"], how="outer", suffixes=("_e", "_m"), indicator=True)
    print("fills merge:", mg["_merge"].value_counts().to_dict())
    both = mg[mg._merge == "both"]
    print("max rel dq diff", float((np.abs(both.dq_e - both.dq_m) / np.abs(both.dq_m)).max()),
          "max fee diff", float(np.abs(both.fee_e - both.fee_m).max()))
    tot_f_e = float(res.funding_paid.to_numpy().sum())
    tot_f_m = sum(a for _, _, a in flog)
    print(f"funding paid engine {tot_f_e:,.4f} mine {tot_f_m:,.4f}")
    pd.DataFrame({"engine": eng, "audit": mine, "rel": rel}, index=res.nav.index).to_csv(OUT / "a01_nav_compare.csv")
    m = res.metrics()
    print({k: m[k] for k in ("cagr", "max_dd", "sharpe", "calmar", "n_trades", "fees_paid", "funding_paid",
                             "deferred_orders", "prelisting_weights", "capped_closes", "reconcile_err")})
    print("per year", m["per_year"])

    # ---- 3 trades by hand from res.fills: one long episode, two short episodes
    from fable.metrics import trades_table
    ep = trades_table(res)
    ep.to_csv(OUT / "a01_episodes.csv", index=False)
    rng = np.random.default_rng(11)
    picks = [ep[(ep.side == "long") & ~ep.open_at_end].sample(1, random_state=3).index[0]]
    picks += list(ep[(ep.side == "short") & ~ep.open_at_end].sample(2, random_state=5).index)
    k0 = res.counters["k0"]
    for j in picks:
        e = ep.loc[j]
        c = e.coin
        allf = res.fills[res.fills.coin == c].sort_values("bar")
        # contracts held over each bar, rebuilt from the fills alone (cumulative dq)
        q_after = allf.groupby("bar")["dq"].sum().cumsum()          # contracts after the fill at close of bar b
        b_entry = int(p.index.get_loc(e.entry_time - p.bar))          # fill bar that opened the episode
        b_exit = int(p.index.get_loc(e.exit_time - p.bar))            # fill bar that closed it
        def held_after(b):
            s_ = q_after.loc[:b]
            return float(s_.iloc[-1]) if len(s_) else 0.0
        q_before = held_after(b_entry - 1)
        pnl_px = fund = 0.0
        for b in range(b_entry, b_exit):                              # held over bar b+1
            q = held_after(b)
            pnl_px += q * (p.close[c].iloc[b + 1] - p.close[c].iloc[b])
            fund += q * p.close[c].iloc[b + 1] * p.fund_charge[c].iloc[b + 1]
        f = allf[(allf.bar >= b_entry) & (allf.bar <= b_exit)]
        fees = float(f.fee.sum())
        # a flip fill is shared between the closed and the opened episode by contracts
        q_open = abs(held_after(b_entry))
        if q_before != 0.0 and np.sign(q_before) != np.sign(held_after(b_entry)):
            fees -= float(f.fee.iloc[0]) * abs(q_before) / (abs(q_before) + q_open)
        q_last = abs(held_after(b_exit - 1)); q_post = held_after(b_exit)
        if q_post != 0.0:
            fees -= float(f.fee.iloc[-1]) * abs(q_post) / (abs(q_post) + q_last)
        print(f"\nTRADE {e.side} {c}: first fill {e.entry_time} (px {p.close[c].iloc[b_entry]:.6g}, contracts {held_after(b_entry):.4g}, before {q_before:.4g})"
              f" .. exit fill {e.exit_time} (px {p.close[c].iloc[b_exit]:.6g}, after {q_post:.4g}); {len(f)} fills")
        print(f"  by hand: price P&L {pnl_px:,.4f}, fees {fees:,.4f}, funding paid {fund:,.4f} -> net {pnl_px - fees - fund:,.4f}")
        print(f"  engine episode: pnl {e.pnl:,.4f} fees {e.fees:,.4f} funding {e.funding:,.4f}")
        fchk = float(np.abs(f.fee - 0.001 * f.dq.abs() * f.price).max())
        pchk = float(np.abs(f.price.to_numpy() - p.close[c].iloc[f.bar.to_numpy()].to_numpy()).max())
        print(f"  max |fee - 10bp*|dq|*px| = {fchk:.2e}; max |fill px - close| = {pchk:.2e}")
        # funding sign sanity: short + positive rate must be received
        print(f"  funding rows over the episode: sum rate {p.fund_charge[c].iloc[b_entry+1:b_exit+1].sum():.5f}")


if __name__ == "__main__":
    main()
