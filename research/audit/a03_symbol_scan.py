"""AUDIT 3c/3d: symbol reuse / redenomination / bad ticks scan on the DEV daily + hourly panels.
Lists: coins with a gap > 30 days of missing bars followed by trading again; single-bar close jumps > 10x
(daily and hourly); bad ticks (high/low wildly off the close and the neighbours); and whether the lead
book held each flagged coin across the event.
Run: PYTHONUTF8=1 ./.venv/Scripts/python.exe research/audit/a03_symbol_scan.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import fable  # noqa: F401,E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from fable.data import load_d1x, load_h1  # noqa: E402
from fable.engine import backtest  # noqa: E402

OUT = Path(__file__).resolve().parents[2] / "results" / "audit"


def main():
    p = load_d1x(dev=True)
    w = pd.read_parquet(OUT / "lead_v1_weights_d1.parquet")
    res = backtest(w, p, start="2021-01-01", rebalance="1D")
    pos = res.positions
    v = p.valid
    rows = []
    # ---- gaps > 30 days followed by trading
    for c in p.coins:
        s = v[c].to_numpy()
        if not s.any():
            continue
        first = int(np.argmax(s))
        last = len(s) - 1 - int(np.argmax(s[::-1]))
        k = first
        while k <= last:
            if not s[k]:
                j = k
                while j <= last and not s[j]:
                    j += 1
                if j - k > 30:
                    pre = p.close[c].iloc[k - 1]
                    post = p.close[c].iloc[j]
                    # held over the gap?  position in the rows of the gap (contracts held over those bars)
                    gap_idx = p.index[k:j + 1]
                    held = pos[c].reindex(gap_idx).fillna(0.0)
                    wgt = w[c].iloc[k - 1:j + 1].abs().max()
                    rows.append({"kind": "gap>30d", "coin": c, "from": p.index[k].date(), "to": p.index[j].date(),
                                 "days": j - k, "px_before": pre, "px_after": post, "ratio": post / pre,
                                 "max_weight_around": wgt, "held_over_gap": bool((held != 0).any()),
                                 "max_contracts_held": float(held.abs().max())})
                k = j
            k += 1
    # ---- daily single-bar jumps > 10x (or < 1/10)
    cl = p.close
    r = cl / cl.shift(1)
    for c in p.coins:
        x = r[c]
        bad = x[(x > 10) | (x < 0.1)]
        for t, val in bad.items():
            i = p.index.get_loc(t)
            held = float(pos[c].get(t, 0.0)) if t in pos.index else 0.0
            rows.append({"kind": "d1 jump>10x", "coin": c, "from": t.date(), "to": t.date(), "days": 1,
                         "px_before": cl[c].iloc[i - 1], "px_after": cl[c].iloc[i], "ratio": float(val),
                         "max_weight_around": float(w[c].iloc[max(0, i - 2):i + 1].abs().max()),
                         "held_over_gap": held != 0.0, "max_contracts_held": abs(held)})
    # ---- daily bad ticks: high > 3x max(open, close) or low < max(open,close)/3 while neighbours calm
    hi, lo, op = p.high, p.low, p.open
    body_hi = np.maximum(op, cl)
    body_lo = np.minimum(op, cl)
    spike_hi = (hi > 3 * body_hi) & p.valid
    spike_lo = (lo < body_lo / 3) & p.valid
    for name, mask in (("d1 high>3x body", spike_hi), ("d1 low<body/3", spike_lo)):
        st = mask.stack()
        for (t, c), flag in st[st].items():
            i = p.index.get_loc(t)
            held = float(pos[c].get(t, 0.0)) if t in pos.index else 0.0
            rows.append({"kind": name, "coin": c, "from": t.date(), "to": t.date(), "days": 1,
                         "px_before": float(cl[c].iloc[i - 1]) if i else np.nan, "px_after": float(cl[c].iloc[i]),
                         "ratio": float((hi[c].iloc[i] / body_hi[c].iloc[i]) if "high" in name else (lo[c].iloc[i] / body_lo[c].iloc[i])),
                         "max_weight_around": float(w[c].iloc[max(0, i - 1):i + 1].abs().max()),
                         "held_over_gap": held != 0.0, "max_contracts_held": abs(held)})
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "a03_symbol_scan_d1.csv", index=False)
    pd.set_option("display.width", 250)
    for kind, g in out.groupby("kind"):
        print(f"\n=== {kind}: {len(g)} events, {int(g.held_over_gap.sum())} with the lead book holding")
        print(g.sort_values("held_over_gap", ascending=False).head(40).to_string(index=False))

    # ---- hourly close jumps > 10x and hourly bad ticks, only coins the book ever held
    held_coins = [c for c in pos.columns if (pos[c] != 0).any()]
    print(f"\nhourly scan over {len(held_coins)} coins the book held")
    hrows = []
    for i in range(0, len(held_coins), 60):
        cs = held_coins[i:i + 60]
        h = load_h1(dev=True, fields=["open", "high", "low", "close", "valid"], coins=cs, start="2020-10-01")
        c_ = h.close
        rr = c_ / c_.shift(1)
        bh = np.maximum(h.open, c_)
        bl = np.minimum(h.open, c_)
        # neighbour test: close jumps >40% and reverts >40% the next hour (a one-bar spike)
        rev = (rr > 1.4) & (rr.shift(-1) < 1 / 1.4) | (rr < 1 / 1.4) & (rr.shift(-1) > 1.4)
        for name, mask in (("h1 jump>10x", (rr > 10) | (rr < 0.1)), ("h1 high>3x body", (h.high > 3 * bh) & h.valid),
                           ("h1 low<body/3", (h.low < bl / 3) & h.valid), ("h1 one-bar spike & revert 40%", rev)):
            st = mask.stack()
            for (t, c), flag in st[st].items():
                d = t.floor("1D")
                held = float(pos[c].get(d, 0.0)) if d in pos.index else 0.0
                hrows.append({"kind": name, "coin": c, "time": t, "close": float(c_[c].loc[t]),
                              "high": float(h.high[c].loc[t]), "low": float(h.low[c].loc[t]),
                              "prev_close": float(c_[c].shift(1).loc[t]), "book_held_that_day": held != 0.0})
        del h
    ho = pd.DataFrame(hrows)
    ho.to_csv(OUT / "a03_symbol_scan_h1.csv", index=False)
    for kind, g in ho.groupby("kind"):
        print(f"\n=== {kind}: {len(g)} events, {int(g.book_held_that_day.sum())} while the lead book held the coin")
        print(g.sort_values("book_held_that_day", ascending=False).head(25).to_string(index=False))


if __name__ == "__main__":
    main()
