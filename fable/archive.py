"""Parsers for the Binance public archive files (data.binance.vision)."""
from __future__ import annotations

import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from .config import ARCHIVE

KCOLS = ["open_time", "open", "high", "low", "close", "volume", "close_time", "quote_volume",
         "count", "taker_buy_volume", "taker_buy_quote_volume", "ignore"]
KKEEP = ["open_time", "open", "high", "low", "close", "volume", "quote_volume", "count",
         "taker_buy_volume", "taker_buy_quote_volume"]


def _read_csv_from_zip(path: Path, names: list[str]) -> pd.DataFrame:
    with zipfile.ZipFile(path) as z:
        raw = z.read(z.namelist()[0])
    if not raw.strip():
        return pd.DataFrame(columns=names)
    has_header = not raw[:1].isdigit() and raw[:1] != b"-"
    df = pd.read_csv(io.BytesIO(raw), header=0 if has_header else None, low_memory=False)
    if df.shape[1] != len(names):
        raise ValueError(f"{path.name}: {df.shape[1]} columns, expected {len(names)}")
    df.columns = names
    return df


def read_kline_zip(path: Path) -> pd.DataFrame:
    """One kline file -> open_time (ms, int64) + numeric fields. Spot files switched to
    microsecond stamps in 2025; those are converted back to milliseconds."""
    df = _read_csv_from_zip(path, KCOLS)[KKEEP]
    if df.empty:
        return df
    ts = df["open_time"].astype("int64")
    if ts.iloc[0] > 10**14:
        ts = ts // 1000
    df["open_time"] = ts
    for c in KKEEP[1:]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def kline_files(sym: str, interval: str, market: str = "um") -> list[Path]:
    """Monthly files then the daily files of months without a monthly file, in time order."""
    base = ARCHIVE / ("futures/um" if market == "um" else "spot")
    mdir = base / "monthly" / "klines" / sym / interval
    ddir = base / "daily" / "klines" / sym / interval
    months = sorted(mdir.glob("*.zip")) if mdir.exists() else []
    have = {p.stem[-7:] for p in months}
    days = [p for p in (sorted(ddir.glob("*.zip")) if ddir.exists() else []) if p.stem[-10:-3] not in have]
    return months + days


def read_klines(sym: str, interval: str, market: str = "um") -> pd.DataFrame:
    parts = [read_kline_zip(p) for p in kline_files(sym, interval, market)]
    parts = [p for p in parts if len(p)]
    if not parts:
        return pd.DataFrame(columns=KKEEP)
    df = pd.concat(parts, ignore_index=True)
    return df.sort_values("open_time").drop_duplicates("open_time", keep="last").reset_index(drop=True)


def read_premium(sym: str, interval: str = "1h") -> pd.DataFrame:
    """Premium-index klines (perp price vs index, as a fraction): open_time + open/high/low/close."""
    base = ARCHIVE / "futures/um"
    mdir = base / "monthly" / "premiumIndexKlines" / sym / interval
    ddir = base / "daily" / "premiumIndexKlines" / sym / interval
    months = sorted(mdir.glob("*.zip")) if mdir.exists() else []
    have = {p.stem[-7:] for p in months}
    days = [p for p in (sorted(ddir.glob("*.zip")) if ddir.exists() else []) if p.stem[-10:-3] not in have]
    parts = []
    for p in months + days:
        d = _read_csv_from_zip(p, KCOLS)[["open_time", "open", "high", "low", "close"]]
        if len(d):
            parts.append(d)
    if not parts:
        return pd.DataFrame(columns=["open_time", "open", "high", "low", "close"])
    df = pd.concat(parts, ignore_index=True)
    df["open_time"] = df["open_time"].astype("int64")
    for c in ("open", "high", "low", "close"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df.sort_values("open_time").drop_duplicates("open_time", keep="last").reset_index(drop=True)


def read_funding(sym: str) -> pd.DataFrame:
    """Settled funding: calc_time (ms), interval hours, rate."""
    d = ARCHIVE / "futures/um/monthly/fundingRate" / sym
    parts = []
    for p in (sorted(d.glob("*.zip")) if d.exists() else []):
        x = _read_csv_from_zip(p, ["calc_time", "funding_interval_hours", "last_funding_rate"])
        if len(x):
            parts.append(x)
    if not parts:
        return pd.DataFrame(columns=["calc_time", "funding_interval_hours", "last_funding_rate"])
    df = pd.concat(parts, ignore_index=True)
    df["calc_time"] = df["calc_time"].astype("int64")
    df["last_funding_rate"] = pd.to_numeric(df["last_funding_rate"], errors="coerce")
    return df.sort_values("calc_time").drop_duplicates("calc_time", keep="last").reset_index(drop=True)


MCOLS = ["create_time", "symbol", "sum_open_interest", "sum_open_interest_value",
         "count_toptrader_long_short_ratio", "sum_toptrader_long_short_ratio",
         "count_long_short_ratio", "sum_taker_long_short_vol_ratio"]
MSHORT = {"sum_open_interest": "oi", "sum_open_interest_value": "oi_usd",
          "count_toptrader_long_short_ratio": "top_acct_lsr", "sum_toptrader_long_short_ratio": "top_pos_lsr",
          "count_long_short_ratio": "glob_acct_lsr", "sum_taker_long_short_vol_ratio": "taker_lsr"}


def read_metrics(sym: str) -> pd.DataFrame:
    """Positioning snapshots every 5 minutes: time (UTC stamp of the snapshot), open interest
    (contracts and USD), top-trader long/short ratios (by accounts and by positions), all-account
    long/short ratio, taker buy/sell volume ratio."""
    d = ARCHIVE / "futures/um/daily/metrics" / sym
    parts = []
    for p in (sorted(d.glob("*.zip")) if d.exists() else []):
        try:
            x = _read_csv_from_zip(p, MCOLS)
        except ValueError:
            continue
        if len(x):
            parts.append(x)
    if not parts:
        return pd.DataFrame(columns=["time", *MSHORT.values()])
    df = pd.concat(parts, ignore_index=True)
    df["time"] = pd.to_datetime(df["create_time"], utc=True, errors="coerce")
    df = df.dropna(subset=["time"]).rename(columns=MSHORT)
    for c in MSHORT.values():
        df[c] = pd.to_numeric(df[c], errors="coerce").astype(np.float64)
    df = df[["time", *MSHORT.values()]].sort_values("time").drop_duplicates("time", keep="last")
    return df.reset_index(drop=True)
