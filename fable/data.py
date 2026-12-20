"""Data access for research. Research code reads DEV data only (bars that open before H).

The sealed panels (with the last 12 months) can be loaded only after docs/FREEZE.json exists,
i.e. after the strategies and the pick rule were frozen and pushed.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from .config import DEV, FREEZE_FILE, H, META, SEALED, STORE
from .panel import Panel

D1_MAP = {"open": "open", "high": "high", "low": "low", "close": "close", "volume": "volume",
          "quote_volume": "qvol", "count": "trades", "taker_buy_quote_volume": "tbq"}


def _require_unsealed():
    if not FREEZE_FILE.exists():
        raise PermissionError("holdout data is sealed until docs/FREEZE.json is written (freeze first)")


def _finish(frames: dict[str, pd.DataFrame], bar, flows=("volume", "qvol", "trades", "tbq")) -> Panel:
    """Raw wide frames (NaN = no bar) -> Panel with flat-filled gaps, valid flag, NaN before listing."""
    close_raw = frames["close"]
    present = close_raw.notna()
    if "trades" in frames:              # a candle with zero trades (frozen after a delisting) is not a bar
        present &= frames["trades"] > 0
    listed = present.cummax()
    close = close_raw.where(present).ffill().where(listed)
    out = {"close": close}
    for f in ("open", "high", "low"):
        out[f] = frames[f].where(present, close)
    for f in flows:
        if f in frames:
            out[f] = frames[f].where(present, 0.0).where(listed)
    out["valid"] = present & listed
    for f, x in frames.items():
        if f not in out:
            out[f] = x
    return Panel(out, bar)


DEAD_AFTER = pd.Timedelta("72h")


def no_funding_when_dead(fc: pd.DataFrame, valid: pd.DataFrame) -> pd.DataFrame:
    """A contract that has not traded for 72 hours is not trading (delisted): it charges no funding.
    (The archive keeps printing default 0.01% funding records for dead symbols: audit finding 6.)
    Uses only the past: bars since the last traded bar."""
    v = valid.reindex(index=fc.index, columns=fc.columns).fillna(False).to_numpy(dtype=bool)
    n = len(v)
    pos = np.arange(n, dtype=np.int32)[:, None]
    last = np.maximum.accumulate(np.where(v, pos, np.int32(-1)), axis=0)
    limit = int(DEAD_AFTER / (fc.index[1] - fc.index[0])) if n > 1 else 1
    dead = (last < 0) | ((pos - last) > limit)
    return fc.where(~dead, 0.0)


def liq_rank_at_close(qvol: pd.DataFrame, valid: pd.DataFrame, per_day: int = 1, win_days: int = 30,
                      min_days: int = 20) -> pd.DataFrame:
    """Liquidity rank (1 = most traded) known at each row's close: median daily quote volume over the
    last `win_days` COMPLETED days, coins that traded on the last completed day only."""
    if per_day == 1:
        dq, dv = qvol, valid
    else:
        dq = qvol.resample("1D").sum(min_count=1)
        dv = valid.resample("1D").max().astype(bool)
    med = dq.where(dv).rolling(win_days, min_periods=min_days).median().where(dv)
    rank = med.rank(axis=1, ascending=False, method="first")
    if per_day != 1:   # a day's rank becomes visible on the base grid when that day has closed
        rank.index = rank.index + pd.Timedelta("1D") - (qvol.index[1] - qvol.index[0])
        rank = rank.reindex(qvol.index, method="ffill")
    return rank


def load_d1(dev: bool = True) -> Panel:
    """Daily candles of every crypto perp (Binance archive 1d files). Extra field liq_rank."""
    if not dev:
        _require_unsealed()
    frames = {}
    for src, dst in D1_MAP.items():
        x = pd.read_parquet(STORE / "d1" / f"{src}.parquet")
        if dev:
            x = x.loc[x.index < H]
        frames[dst] = x.astype("float64")
    p = _finish(frames, "1D")
    p = p.with_fields(liq_rank=liq_rank_at_close(p.qvol, p.valid))
    if (STORE / "funding").exists():
        day = pd.Timedelta("1D")
        fc = load_fund_charge(p.coins, p.index, day, dev=dev)
        # signal: funding settled in the 24h before the close and already known at the close
        # (the settlement stamped exactly at the close is charged on this bar but known only afterwards)
        sig = np.zeros((len(p.index), len(p.coins)))
        for j, c in enumerate(p.coins):
            try:
                f = load_funding_events(c, dev=dev)
            except FileNotFoundError:
                continue
            known_open = (f["time"] + pd.Timedelta("1min")).dt.ceil(day) - day
            pos = p.index.get_indexer(pd.DatetimeIndex(known_open))
            ok = pos >= 0
            np.add.at(sig[:, j], pos[ok], f["last_funding_rate"].to_numpy()[ok])
        fc = no_funding_when_dead(fc, p.valid)
        p = p.with_fields(fund_charge=fc, fund_1d=pd.DataFrame(sig, index=p.index, columns=p.coins).where(p.listed))
    return p


def load_h1(dev: bool = True, fields=None, coins=None, start=None) -> Panel:
    """Hourly panel built from the 5-minute store (scripts/build_panels.py). It is big (677 coins x 52k
    hours): pass `fields` (close and valid always come along), and `coins` / `start` to load less."""
    if not dev:
        _require_unsealed()
    d = (DEV if dev else SEALED) / "h1"
    names = sorted(p.stem for p in d.glob("*.parquet"))
    if fields is not None:
        need = {"close", "valid"} | set(fields)
        names = [n for n in names if n in need]
    cols = list(coins) if coins is not None else None
    frames = {}
    for n in names:
        x = pd.read_parquet(d / f"{n}.parquet", columns=cols)
        if start is not None:
            x = x.loc[x.index >= pd.Timestamp(start, tz="UTC")]
        frames[n] = x
    frames["valid"] = frames["valid"].astype(bool)
    return Panel(frames, "1h")


def load_d1x(dev: bool = True, fields=None) -> Panel:
    """Daily panel with EVERY field of the hourly panel (candles, flows, funding, positioning, premium,
    spot, liq_rank), one row per UTC day, value known at the day's close (00:00 UTC of the next day)."""
    if not dev:
        _require_unsealed()
    d = (DEV if dev else SEALED) / "d1x"
    names = sorted(p.stem for p in d.glob("*.parquet"))
    if fields is not None:
        need = {"open", "high", "low", "close", "volume", "valid", "fund_charge", "liq_rank"} | set(fields)
        names = [n for n in names if n in need]
    frames = {n: pd.read_parquet(d / f"{n}.parquet") for n in names}
    frames["valid"] = frames["valid"].astype(bool)
    for n in ("open", "high", "low", "close", "fund_charge"):
        frames[n] = frames[n].astype("float64")
    return Panel(frames, "1D")


def load_m5(coins, dev: bool = True, fields=("open", "high", "low", "close", "volume", "qvol", "tbq", "trades")) -> Panel:
    """5-minute panel for a list of coins (dense grid from the first bar of the earliest coin)."""
    if not dev:
        _require_unsealed()
    per = {}
    for c in coins:
        df = pd.read_parquet(STORE / "kl5m" / f"{c.upper()}USDT.parquet")
        df.index = pd.to_datetime(df.pop("open_time"), unit="ms", utc=True)
        if dev:
            df = df.loc[df.index < H]
        per[c] = df
    start = min(d.index[0] for d in per.values())
    end = max(d.index[-1] for d in per.values())
    grid = pd.date_range(start, end, freq="5min", tz="UTC", name="open_time")
    ren = {"quote_volume": "qvol", "taker_buy_quote_volume": "tbq", "count": "trades"}
    frames = {}
    for f in fields:
        src = {v: k for k, v in ren.items()}.get(f, f)
        frames[f] = pd.DataFrame({c: d[src].reindex(grid) for c, d in per.items()}).astype("float64")
    p = _finish(frames, "5min")
    fc = no_funding_when_dead(load_fund_charge(coins, grid, pd.Timedelta("5min"), dev=dev), p.valid)
    return p.with_fields(fund_charge=fc)


def load_funding_events(coin: str, dev: bool = True) -> pd.DataFrame:
    f = pd.read_parquet(STORE / "funding" / f"{coin.upper()}USDT.parquet")
    f["time"] = pd.to_datetime(f["calc_time"], unit="ms", utc=True).dt.round("1min")
    if dev:
        f = f[f["time"] <= H]
    return f


def load_fund_charge(coins, grid: pd.DatetimeIndex, bar: pd.Timedelta, dev: bool = True) -> pd.DataFrame:
    """Engine input (NOT a signal): rate[k, c] = sum of funding rates whose settlement falls on the
    close of bar k or strictly inside bar k (charged on the position held over bar k)."""
    m = np.zeros((len(grid), len(coins)))
    for j, c in enumerate(coins):
        try:
            f = load_funding_events(c, dev=dev)
        except FileNotFoundError:
            continue
        charge_open = f["time"].dt.ceil(bar) - bar
        pos = grid.get_indexer(pd.DatetimeIndex(charge_open))
        ok = pos >= 0
        np.add.at(m[:, j], pos[ok], f["last_funding_rate"].to_numpy()[ok])
    return pd.DataFrame(m, index=grid, columns=list(coins))


def data_end() -> pd.Timestamp:
    return pd.Timestamp(json.loads((META / "T.json").read_text())["T"])
