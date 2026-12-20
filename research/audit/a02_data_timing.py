"""AUDIT 2: timing / look-ahead of the data layer, recomputed from the RAW Binance archive zips
(own zip/csv parsing, no fable.archive / store code). Only rows that close at or before 2025-12-20 00:00 UTC.

For each coin, random hourly rows (incl. rows whose close is a funding settlement) and random daily rows:
  close, qvol, tbq (h1 and d1x), fund_charge, fund_cum (settlement AT the close must not be in it yet),
  oi + glob_acct_lsr (snapshot stamped <= close - 5 min), prem (h1, d1x), liq_rank (d1x, h1) by an explicit
  loop over the 30 completed days. Also: does the metrics stamp mean "price at the stamp"? (oi_usd/oi vs 5m closes)
Run: PYTHONUTF8=1 ./.venv/Scripts/python.exe research/audit/a02_data_timing.py
"""
import io
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import fable  # noqa: F401,E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from fable.data import load_d1x, load_h1  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
ARC = ROOT / "data" / "archive" / "futures" / "um"
OUT = ROOT / "results" / "audit"
SEAL = pd.Timestamp("2025-12-20", tz="UTC")
HOUR, DAY, M5 = pd.Timedelta("1h"), pd.Timedelta("1D"), pd.Timedelta("5min")
COINS = ["btc", "ldo", "luna", "srm", "wif", "trump"]
N_H, N_D = 24, 20


def zcsv(path):
    with zipfile.ZipFile(path) as z:
        raw = z.read(z.namelist()[0])
    if not raw.strip():
        return pd.DataFrame()
    hdr = 0 if not raw[:1].isdigit() else None
    return pd.read_csv(io.BytesIO(raw), header=hdr)


def k5(sym, day):
    """raw 5m klines covering the UTC day `day` (monthly file if present, else the daily file)."""
    m = ARC / "monthly" / "klines" / sym / "5m" / f"{sym}-5m-{day:%Y-%m}.zip"
    d = ARC / "daily" / "klines" / sym / "5m" / f"{sym}-5m-{day:%Y-%m-%d}.zip"
    src = m if m.exists() else d
    if not src.exists():
        return None
    df = zcsv(src)
    df = df.iloc[:, :11]
    df.columns = ["ot", "o", "h", "l", "c", "v", "ct", "qv", "n", "tbv", "tbq"]
    df["ot"] = pd.to_datetime(df["ot"].astype("int64"), unit="ms", utc=True)
    return df


_kcache = {}


def bars(sym, t0, t1):
    """5m rows with open time in [t0, t1)."""
    out = []
    for day in pd.date_range(t0.floor("D"), (t1 - M5).floor("D"), freq="D"):
        key = (sym, f"{day:%Y-%m}") if (ARC / "monthly" / "klines" / sym / "5m" / f"{sym}-5m-{day:%Y-%m}.zip").exists() else (sym, f"{day:%Y-%m-%d}")
        if key not in _kcache:
            _kcache[key] = k5(sym, day)
        df = _kcache[key]
        if df is not None:
            out.append(df[(df.ot >= max(t0, day)) & (df.ot < min(t1, day + DAY))])
    return pd.concat(out) if out else pd.DataFrame()


def funding_raw(sym):
    parts = [zcsv(p) for p in sorted((ARC / "monthly" / "fundingRate" / sym).glob("*.zip"))]
    f = pd.concat([x for x in parts if len(x)])
    f.columns = ["calc_time", "hrs", "rate"]
    f["t_exact"] = pd.to_datetime(f["calc_time"].astype("int64"), unit="ms", utc=True)
    f = f.sort_values("t_exact").drop_duplicates("calc_time")
    return f[f.t_exact < SEAL + DAY]


def metrics_raw(sym, day):
    p = ARC / "daily" / "metrics" / sym / f"{sym}-metrics-{day:%Y-%m-%d}.zip"
    if not p.exists():
        return None
    m = zcsv(p)
    m["t"] = pd.to_datetime(m["create_time"], utc=True)
    return m.sort_values("t")


def prem_raw(sym, t):
    m = ARC / "monthly" / "premiumIndexKlines" / sym / "1h" / f"{sym}-1h-{t:%Y-%m}.zip"
    d = ARC / "daily" / "premiumIndexKlines" / sym / "1h" / f"{sym}-1h-{t:%Y-%m-%d}.zip"
    src = m if m.exists() else d
    if not src.exists():
        return np.nan
    x = zcsv(src)
    ot = pd.to_datetime(x.iloc[:, 0].astype("int64"), unit="ms", utc=True)
    r = x[ot == t]
    return float(r.iloc[0, 4]) if len(r) else np.nan


def close_enough(a, b, rtol=2e-6):
    if (a != a) and (b != b):
        return True
    return abs(a - b) <= rtol * max(abs(a), abs(b), 1e-12)


def main():
    rng = np.random.default_rng(20251219)
    d1 = load_d1x(dev=True)
    log = []
    worst = {}

    def rec(kind, coin, t, field, exp, got, ok, note=""):
        log.append({"kind": kind, "coin": coin, "row": t, "field": field, "expected_raw": exp, "panel": got,
                    "ok": bool(ok), "note": note})

    for coin in COINS:
        sym = coin.upper() + "USDT"
        h = load_h1(dev=True, coins=[coin], fields=["close", "qvol", "tbq", "valid", "fund_charge", "fund_cum",
                                                    "oi", "glob_acct_lsr", "prem", "liq_rank"])
        hv = h.valid[coin]
        cand = hv.index[hv.to_numpy() & (hv.index >= pd.Timestamp("2020-09-10", tz="UTC")) & (hv.index + HOUR <= SEAL)]
        fr = funding_raw(sym)
        fr["t_min"] = fr.t_exact.dt.round("1min")
        settle_close = set((fr.t_min - HOUR).tolist())
        at_settle = [t for t in cand if t in settle_close]
        pick_h = list(rng.choice(cand, size=N_H - 6, replace=False)) + list(rng.choice(at_settle, size=6, replace=False))
        # ---- hourly rows
        for t in sorted(pick_h):
            t = pd.Timestamp(t)
            close = t + HOUR
            b = bars(sym, t, close)
            if len(b):
                rec("h1", coin, t, "close", float(b.c.iloc[-1]), float(h.close[coin].loc[t]), close_enough(b.c.iloc[-1], h.close[coin].loc[t]))
                rec("h1", coin, t, "qvol", float(b.qv.sum()), float(h.qvol[coin].loc[t]), close_enough(b.qv.sum(), h.qvol[coin].loc[t], 1e-6))
                rec("h1", coin, t, "tbq", float(b.tbq.sum()), float(h.tbq[coin].loc[t]), close_enough(b.tbq.sum(), h.tbq[coin].loc[t], 1e-6))
            # funding charged on this bar: settlements in (open, close]   (minute-rounded stamps)
            ch = fr[(fr.t_min > t) & (fr.t_min <= close)]
            exp = float(ch.rate.sum())
            rec("h1", coin, t, "fund_charge", exp, float(h.fund_charge[coin].loc[t]), close_enough(exp, h.fund_charge[coin].loc[t], 1e-9),
                f"{len(ch)} settlement(s), at close: {bool((ch.t_min == close).any())}")
            # fund_cum: only settlements known at the close (stamp + 1 min <= close) -> one AT the close is excluded
            known = fr[fr.t_min + pd.Timedelta("1min") <= close]
            exp_c = float(known.rate.cumsum().iloc[-1]) if len(known) else np.nan
            incl = float(fr[fr.t_min <= close].rate.sum())
            got_c = float(h.fund_cum[coin].loc[t])
            rec("h1", coin, t, "fund_cum", exp_c, got_c, close_enough(exp_c, got_c, 1e-9),
                f"settlement at close excluded: {not close_enough(incl, got_c, 1e-12) if (fr.t_min == close).any() else 'n/a'}")
            # positioning: last snapshot with stamp <= close - 5 min
            ms = [metrics_raw(sym, d) for d in {(close - pd.Timedelta("5min")).floor("D"), (close - DAY).floor("D")}]
            ms = [m for m in ms if m is not None]
            if ms:
                m = pd.concat(ms).sort_values("t")
                m = m[m.t + pd.Timedelta("5min") <= close]
                if len(m):
                    last = m.iloc[-1]
                    rec("h1", coin, t, "oi", float(last.sum_open_interest), float(h.oi[coin].loc[t]),
                        close_enough(float(last.sum_open_interest), float(h.oi[coin].loc[t]), 1e-6), f"stamp {last.t}")
                    rec("h1", coin, t, "glob_acct_lsr", float(last.count_long_short_ratio), float(h.glob_acct_lsr[coin].loc[t]),
                        close_enough(float(last.count_long_short_ratio), float(h.glob_acct_lsr[coin].loc[t]), 1e-6), f"stamp {last.t}")
            pr = prem_raw(sym, t)
            rec("h1", coin, t, "prem", pr, float(h.prem[coin].loc[t]), close_enough(pr, float(h.prem[coin].loc[t]), 1e-6))
        # ---- daily rows
        dv = d1.valid[coin]
        dc = dv.index[dv.to_numpy() & (dv.index >= pd.Timestamp("2020-09-10", tz="UTC")) & (dv.index + DAY <= SEAL)]
        pick_d = sorted(rng.choice(dc, size=N_D, replace=False))
        for t in pick_d:
            t = pd.Timestamp(t)
            close = t + DAY
            b = bars(sym, t, close)
            if len(b):
                rec("d1x", coin, t, "close", float(b.c.iloc[-1]), float(d1.close[coin].loc[t]), close_enough(b.c.iloc[-1], d1.close[coin].loc[t]))
                rec("d1x", coin, t, "qvol", float(b.qv.sum()), float(d1.qvol[coin].loc[t]), close_enough(b.qv.sum(), d1.qvol[coin].loc[t], 1e-5))
                rec("d1x", coin, t, "tbq", float(b.tbq.sum()), float(d1.tbq[coin].loc[t]), close_enough(b.tbq.sum(), d1.tbq[coin].loc[t], 1e-5))
            ch = fr[(fr.t_min > t) & (fr.t_min <= close)]
            rec("d1x", coin, t, "fund_charge", float(ch.rate.sum()), float(d1.fund_charge[coin].loc[t]),
                close_enough(float(ch.rate.sum()), float(d1.fund_charge[coin].loc[t]), 1e-7), f"{len(ch)} settlements")
            known = fr[fr.t_min + pd.Timedelta("1min") <= close]
            exp_c = float(known.rate.sum())
            rec("d1x", coin, t, "fund_cum", exp_c, float(d1.fund_cum[coin].loc[t]), close_enough(exp_c, float(d1.fund_cum[coin].loc[t]), 1e-6),
                f"00:00 settlement excluded: {not close_enough(float(fr[fr.t_min <= close].rate.sum()), float(d1.fund_cum[coin].loc[t]), 1e-9)}")
            # d1x snapshot = last hourly value of the day (h1 row 23:00)
            m = metrics_raw(sym, t)
            if m is not None:
                mm = m[m.t + pd.Timedelta("5min") <= close]
                if len(mm):
                    rec("d1x", coin, t, "oi", float(mm.iloc[-1].sum_open_interest), float(d1.oi[coin].loc[t]),
                        close_enough(float(mm.iloc[-1].sum_open_interest), float(d1.oi[coin].loc[t]), 1e-6), f"stamp {mm.iloc[-1].t}")
            pr = prem_raw(sym, t + pd.Timedelta("23h"))
            rec("d1x", coin, t, "prem", pr, float(d1.prem[coin].loc[t]), close_enough(pr, float(d1.prem[coin].loc[t]), 1e-6))
        # ---- liq_rank: explicit recomputation on 5 dates (uses the d1x qvol panel, itself checked above)
        for t in sorted(rng.choice(pick_d, size=5, replace=False)):
            t = pd.Timestamp(t)
            i = d1.index.get_loc(t)
            meds = {}
            QV, VA = d1.qvol.to_numpy(dtype=float), d1.valid.to_numpy()
            for ci, c in enumerate(d1.coins):
                if not VA[i, ci]:
                    continue
                vals = [QV[j, ci] for j in range(max(0, i - 29), i + 1) if VA[j, ci]]
                if len(vals) >= 20:
                    meds[c] = float(np.median(vals))
            order = sorted(meds, key=lambda c: (-meds[c], d1.coins.index(c)))
            exp = order.index(coin) + 1 if coin in meds else np.nan
            got = float(d1.liq_rank[coin].loc[t])
            rec("d1x", coin, t, "liq_rank", exp, got, (exp == got) or (exp != exp and got != got),
                f"30d median {meds.get(coin, np.nan):,.0f}")
            # hourly: rank of day t visible from the 23:00 row of day t (closes at t+1D), not at 22:00
            h23 = float(h.liq_rank[coin].loc[t + pd.Timedelta("23h")])
            h22 = float(h.liq_rank[coin].loc[t + pd.Timedelta("22h")])
            prev = float(d1.liq_rank[coin].iloc[i - 1])
            rec("h1", coin, t + pd.Timedelta("23h"), "liq_rank", got, h23, (got == h23) or (got != got and h23 != h23),
                f"22:00 row = {h22} (previous day's daily rank {prev})")
        del h
        print(f"{coin}: checked", flush=True)
    df = pd.DataFrame(log)
    df.to_csv(OUT / "a02_data_timing.csv", index=False)
    pd.set_option("display.width", 250)
    print(df.groupby(["kind", "field"]).ok.agg(["sum", "count"]).to_string())
    bad = df[~df.ok]
    print(f"\nFAILED cells: {len(bad)}")
    print(bad.to_string(index=False) if len(bad) else "")
    print("\nsample of settlement-at-close rows:")
    print(df[(df.field.isin(["fund_charge", "fund_cum"])) & df.note.str.contains("True|at close: True")].head(12).to_string(index=False))


if __name__ == "__main__":
    main()
