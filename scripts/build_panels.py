"""data/store (per-symbol parquet) -> hourly research panels.

  data/sealed/h1/<field>.parquet   full history (readable by research code only after the freeze)
  data/dev/h1/<field>.parquet      bars that OPEN before H
  data/sealed/d1x, data/dev/d1x    the same fields per UTC day (candle fields aggregated, flows summed,
                                   snapshots = last value of the day, prem_avg = mean of the day)

Every field is wide: rows = hour open time (UTC), columns = coins. A value at row t is what was
known at the close of that hour (t + 1h):
  open high low close volume qvol trades tbq   hourly candle from the 5-minute bars (tbq = taker BUY quote volume)
  nvalid valid                                 5-minute bars WITH TRADES in the hour / any (zero-trade candles are not bars)
  rv rvp                                       realized variance of the hour from 5m closes; its up-move part
  fund_charge                                  ENGINE ONLY: sum of funding rates settled inside the hour or at its close
  fund_cum fund_last fund_ph                   SIGNALS: cumulative settled funding known at the close (difference it
                                               for any window), last settled rate, last rate per hour of its interval
  oi oi_usd top_acct_lsr top_pos_lsr glob_acct_lsr taker_lsr   positioning snapshot stamped <= close - 5 min
  prem prem_avg                                premium index (perp vs index) at the hour's close / mean of its o,h,l,c
  sp_close sp_qvol sp_tbq sp_trades            Binance spot candle of the same hour (price scaled like the perp)
  liq_rank                                     liquidity rank from the 30 COMPLETED days before (1 = most traded)
"""
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fable  # noqa: F401,E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from fable.config import DEV, FUNDING_LAG, H, METRICS_LAG, META, SEALED, STORE, sym_to_coin  # noqa: E402
from fable.data import liq_rank_at_close, no_funding_when_dead  # noqa: E402
from fable.panel import asof_known  # noqa: E402

HOUR = pd.Timedelta("1h")
M_COLS = ["oi", "oi_usd", "top_acct_lsr", "top_pos_lsr", "glob_acct_lsr", "taker_lsr"]
F64 = {"open", "high", "low", "close", "fund_charge", "fund_cum", "sp_close"}


def one(sym: str):
    p = STORE / "kl5m" / f"{sym}.parquet"
    if not p.exists():
        return sym, None
    df = pd.read_parquet(p)
    idx = pd.DatetimeIndex(pd.to_datetime(df["open_time"], unit="ms", utc=True))
    df.index = idx
    lr = np.log(df["close"]).diff()
    lr.iloc[0] = np.log(df["close"].iloc[0] / df["open"].iloc[0])
    # a return across a gap of missing 5m bars belongs to the bar where trading resumed
    df["_live"] = (df["count"] > 0).astype("float64")       # a 5m candle counts only if something traded in it
    df["_r2"] = lr * lr
    df["_r2p"] = np.where(lr > 0, lr * lr, 0.0)
    g = df.resample("1h", label="left", closed="left")
    out = pd.DataFrame({
        "open": g["open"].first(), "high": g["high"].max(), "low": g["low"].min(), "close": g["close"].last(),
        "volume": g["volume"].sum(min_count=1), "qvol": g["quote_volume"].sum(min_count=1),
        "trades": g["count"].sum(min_count=1), "tbq": g["taker_buy_quote_volume"].sum(min_count=1),
        "nvalid": g["_live"].sum().astype("float64"), "rv": g["_r2"].sum(min_count=1), "rvp": g["_r2p"].sum(min_count=1),
    })
    # drop a last hour that is not complete (its close lies beyond the data)
    last_close_5m = idx[-1] + pd.Timedelta("5min")
    out = out[out.index + HOUR <= last_close_5m]
    grid = out.index
    if len(grid) == 0:
        return sym, None
    # ---- funding
    fp = STORE / "funding" / f"{sym}.parquet"
    if fp.exists():
        f = pd.read_parquet(fp)
        st = pd.to_datetime(f["calc_time"], unit="ms", utc=True).dt.round("1min")
        rate = f["last_funding_rate"].to_numpy(dtype="float64")
        charge_open = st.dt.ceil("1h") - HOUR
        pos = grid.get_indexer(pd.DatetimeIndex(charge_open))
        ok = pos >= 0
        fc = np.zeros(len(grid))
        np.add.at(fc, pos[ok], rate[ok])
        out["fund_charge"] = fc
        known = pd.DatetimeIndex(st + FUNDING_LAG)
        out["fund_cum"] = asof_known(np.cumsum(np.nan_to_num(rate)), known, grid, HOUR)
        out["fund_last"] = asof_known(rate, known, grid, HOUR)
        hours = st.diff().dt.total_seconds().div(3600).round().clip(1, 8).bfill().to_numpy()
        out["fund_ph"] = asof_known(rate / hours, known, grid, HOUR)
    # ---- positioning snapshots
    mp = STORE / "metrics" / f"{sym}.parquet"
    if mp.exists():
        m = pd.read_parquet(mp)
        known = pd.DatetimeIndex(m["time"]) + METRICS_LAG
        for c in M_COLS:
            out[c] = asof_known(m[c].to_numpy(), known, grid, HOUR)
    # ---- premium index
    pp = STORE / "prem1h" / f"{sym}.parquet"
    if pp.exists():
        q = pd.read_parquet(pp)
        q.index = pd.to_datetime(q["open_time"], unit="ms", utc=True)
        q = q[~q.index.duplicated(keep="last")]
        out["prem"] = q["close"].reindex(grid)
        out["prem_avg"] = q[["open", "high", "low", "close"]].mean(axis=1).reindex(grid)
    # ---- spot
    sp = STORE / "spot1h" / f"{sym}.parquet"
    if sp.exists():
        s = pd.read_parquet(sp)
        s.index = pd.to_datetime(s["open_time"], unit="ms", utc=True)
        s = s[~s.index.duplicated(keep="last")]
        out["sp_close"] = s["close"].reindex(grid)
        out["sp_qvol"] = s["quote_volume"].reindex(grid)
        out["sp_tbq"] = s["taker_buy_quote_volume"].reindex(grid)
        out["sp_trades"] = s["count"].reindex(grid)
    for c in out.columns:
        if c not in F64:
            out[c] = out[c].astype("float32")
    return sym, out


SUMS = {"volume", "qvol", "trades", "tbq", "nvalid", "rv", "rvp", "fund_charge", "sp_qvol", "sp_tbq", "sp_trades"}


def write(frames: dict, name: str):
    """Full history under data/sealed, bars that open before H under data/dev. Each file is written
    next to its target and swapped in, so a reader never sees half a file."""
    for where, cut in ((SEALED / name, None), (DEV / name, H)):
        where.mkdir(parents=True, exist_ok=True)
        for f, x in frames.items():
            y = x if cut is None else x.loc[x.index < cut]
            if f == "valid":
                y = y.astype(bool)
            elif f not in F64:
                y = y.astype("float32")
            tmp = where / f"{f}.parquet.tmp"
            y.to_parquet(tmp)
            for _ in range(60):
                try:
                    os.replace(tmp, where / f"{f}.parquet")
                    break
                except PermissionError:
                    time.sleep(1.0)
        print(f"wrote {where} ({len(frames)} fields, rows to {'T' if cut is None else cut})", flush=True)


def main():
    syms = [s for s in (META / "crypto_symbols.txt").read_text(encoding="utf-8").split() if s]
    with ProcessPoolExecutor(max_workers=8) as ex:
        res = [(s, d) for s, d in ex.map(one, syms, chunksize=4) if d is not None]
    print(f"{len(res)} symbols with hourly data", flush=True)
    start = min(d.index[0] for _, d in res)
    end = max(d.index[-1] for _, d in res)
    grid = pd.date_range(start, end, freq="1h", tz="UTC", name="open_time")
    coins = [sym_to_coin(s) for s, _ in res]
    fields = sorted({c for _, d in res for c in d.columns})
    wide = {}
    for f in fields:
        wide[f] = pd.DataFrame({sym_to_coin(s): (d.pop(f) if f in d.columns else pd.Series(dtype="float32"))
                                for s, d in res}).reindex(grid)[coins]
    del res
    close_raw = wide["close"]
    # tradable hour = at least one 5m candle with trades. After a delisting the exchange keeps printing
    # frozen zero-trade candles: those are NOT bars (audit finding 1), the price is simply carried flat.
    present = close_raw.notna() & (wide["nvalid"] > 0)
    listed = present.cummax()
    close = close_raw.where(present).ffill().where(listed)
    for f in ("open", "high", "low"):
        wide[f] = wide[f].where(present, close)
    wide["close"] = close
    for f in ("volume", "qvol", "trades", "tbq", "nvalid", "rv", "rvp"):
        wide[f] = wide[f].where(present, 0.0).where(listed)
    wide["valid"] = present & listed
    # a contract that has not traded for 72 hours charges no funding (dead symbols keep default records)
    wide["fund_charge"] = no_funding_when_dead(wide["fund_charge"].fillna(0.0), wide["valid"])
    wide["liq_rank"] = liq_rank_at_close(wide["qvol"], wide["valid"], per_day=24)
    T = grid[-1] + HOUR
    write(wide, "h1")
    # ---- the same fields per UTC day (only complete days)
    day = {}
    for f, x in wide.items():
        if f in ("valid", "liq_rank"):
            continue
        g = x.resample("1D")
        if f == "open":
            y = g.first()
        elif f == "high":
            y = g.max()
        elif f == "low":
            y = g.min()
        elif f in SUMS:
            y = g.sum(min_count=1)
        elif f == "prem_avg":
            y = g.mean()
        else:
            y = g.last()
        day[f] = y.loc[y.index + pd.Timedelta("1D") <= T]
    dv = wide["valid"].resample("1D").max().astype(bool)
    day["valid"] = dv.loc[dv.index + pd.Timedelta("1D") <= T]
    day["liq_rank"] = liq_rank_at_close(day["qvol"].astype("float64"), day["valid"])
    write(day, "d1x")
    print("hourly grid", grid[0], "->", grid[-1], "| coins", len(coins), "| fields", sorted(wide))
    print("last complete hour closes at", T)


if __name__ == "__main__":
    main()
