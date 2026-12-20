"""Panel = candles of many coins on one common UTC grid (any bar size).

Conventions (they decide every timing question; same as kidze-opus / kidze-desk):
- Every frame is indexed by the bar OPEN time (UTC). The bar at index t covers [t, t+bar) and
  CLOSES at t+bar. A value stored at row t is known at that bar's close, never earlier.
- A strategy's weight at row t is decided at that bar's close using rows <= t only.
- Missing bars are forward-filled flat (open=high=low=close=previous close, flows 0) and flagged
  valid=False. Before a coin is listed its prices are NaN and valid=False.
- Side inputs stored in the panel (funding_rate, open interest, long/short ratios, premium, spot
  flows ...) are already aligned point-in-time: row t holds only what was known at t's close.
- Higher timeframes: `panel.resample("4h")` builds complete candles; `htf.to_base(x)` (alias
  `to_5m`) puts a value of a higher-timeframe bar on the base grid from the moment that bar has
  CLOSED, never earlier.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

PRICE = ("open", "high", "low", "close")
# how each field aggregates to a higher timeframe; anything not listed = "last" (a state)
AGG = {"open": "first", "high": "max", "low": "min", "close": "last",
       "volume": "sum", "qvol": "sum", "tbq": "sum", "tbv": "sum", "trades": "sum",
       "sp_qvol": "sum", "sp_tbq": "sum", "sp_trades": "sum"}


class Panel:
    def __init__(self, frames: dict[str, pd.DataFrame], bar, ext: pd.DataFrame | None = None):
        self.f = dict(frames)
        self.bar = pd.Timedelta(bar)
        for k in ("close", "valid"):          # the engine needs only these two; the rest is optional
            if k not in self.f:
                raise KeyError(f"panel needs field {k}")
        self.ext = ext if ext is not None else pd.DataFrame(index=self.f["close"].index)

    def __getattr__(self, name):
        f = self.__dict__.get("f")
        if f is not None and name in f:
            return f[name]
        raise AttributeError(name)

    # ---- shape -------------------------------------------------------------------------
    @property
    def index(self) -> pd.DatetimeIndex:
        return self.f["close"].index

    @property
    def coins(self) -> list[str]:
        return list(self.f["close"].columns)

    @property
    def fields(self) -> list[str]:
        return list(self.f)

    def __len__(self) -> int:
        return len(self.f["close"])

    @property
    def listed(self) -> pd.DataFrame:
        return self.f["close"].notna()

    def has(self, name: str) -> bool:
        return name in self.f

    def coin(self, c: str) -> pd.DataFrame:
        return pd.DataFrame({k: v[c] for k, v in self.f.items()})

    # ---- slicing (used by the look-ahead checks) ---------------------------------------
    def head_rows(self, n: int) -> "Panel":
        return Panel({k: v.iloc[:n].copy() for k, v in self.f.items()}, self.bar, ext=self.ext.iloc[:n].copy())

    def subset(self, coins) -> "Panel":
        coins = list(coins)
        return Panel({k: v[coins].copy() for k, v in self.f.items()}, self.bar, ext=self.ext.copy())

    def window(self, start=None, end=None) -> "Panel":
        sl = slice(start, end)
        return Panel({k: v.loc[sl] for k, v in self.f.items()}, self.bar, ext=self.ext.loc[sl])

    def with_fields(self, **frames) -> "Panel":
        f = dict(self.f)
        f.update(frames)
        return Panel(f, self.bar, ext=self.ext)

    # ---- higher timeframes -------------------------------------------------------------
    def resample(self, rule: str, origin="epoch") -> "HTF":
        return HTF(self, rule, origin)


class HTF(Panel):
    """Higher-timeframe candles built from a Panel. Index = HTF bar open time. It is itself a
    Panel (fields aggregated lazily), plus `to_base(x)` to go back to the base grid."""

    def __init__(self, base: Panel, rule: str, origin="epoch"):
        bar = pd.Timedelta(rule)
        if bar % base.bar != pd.Timedelta(0) or bar < base.bar:
            raise ValueError("rule must be a positive multiple of the base bar")
        self._base = base
        self._kw = dict(rule=bar, origin=origin, label="left", closed="left")
        self._cache: dict[str, pd.DataFrame] = {}
        self.bar = bar
        self.bar_len = bar
        self.base_index = base.index
        self.base_bar = base.bar
        self.f = _LazyFields(self)
        self._ext = None

    def _agg(self, name: str) -> pd.DataFrame:
        if name in self._cache:
            return self._cache[name]
        b = self._base
        if name == "nvalid":
            out = b.f["valid"].astype("int64").resample(**self._kw).sum()
        elif name == "valid":
            out = self._agg("nvalid") > 0
        else:
            x = b.f[name]
            how = AGG.get(name, "last")
            r = x.resample(**self._kw)
            if how == "sum":
                out = r.sum(min_count=1)
            elif how == "first":
                out = r.first()
            elif how == "max":
                out = r.max()
            elif how == "min":
                out = r.min()
            else:
                out = r.last()
        self._cache[name] = out
        return out

    @property
    def ext(self) -> pd.DataFrame:
        if self._ext is None:
            self._ext = self._base.ext.resample(**self._kw).last()
        return self._ext

    @ext.setter
    def ext(self, v):  # Panel.__init__ is not called for HTF
        self._ext = v

    @property
    def index(self) -> pd.DatetimeIndex:
        return self._agg("close").index

    @property
    def coins(self) -> list[str]:
        return self._base.coins

    @property
    def fields(self) -> list[str]:
        return list(self._base.f) + ["nvalid"]

    def __len__(self) -> int:
        return len(self._agg("close"))

    def has(self, name: str) -> bool:
        return name in self._base.f or name == "nvalid"

    def to_base(self, obj):
        """Map values indexed by HTF open time onto the base grid, visible only after the HTF bar closed.
        The last (possibly incomplete) HTF bar never shows: its close lies beyond the data."""
        shifted = obj.copy()
        shifted.index = obj.index + self.bar_len - self.base_bar
        return shifted.reindex(self.base_index, method="ffill")

    to_5m = to_base

    def materialize(self) -> Panel:
        """A plain Panel at this timeframe (all fields aggregated now)."""
        frames = {k: self._agg(k) for k in self._base.f}
        return Panel(frames, self.bar, ext=self.ext)

    def head_rows(self, n):  # pragma: no cover - slicing is done on the base panel
        raise NotImplementedError("slice the base panel, then resample")

    subset = window = with_fields = head_rows


class _LazyFields(dict):
    def __init__(self, htf: HTF):
        super().__init__()
        self._h = htf

    def __contains__(self, k):
        return self._h.has(k)

    def __getitem__(self, k):
        if not self._h.has(k):
            raise KeyError(k)
        return self._h._agg(k)

    def __iter__(self):
        return iter(self._h.fields)

    def keys(self):
        return self._h.fields

    def items(self):
        return [(k, self._h._agg(k)) for k in self._h.fields]


def asof_known(values, known_at, grid: pd.DatetimeIndex, bar: pd.Timedelta) -> np.ndarray:
    """Value at row t = the last observation with known_at <= close of bar t (= t + bar)."""
    s = pd.Series(np.asarray(values, dtype="float64"), index=pd.DatetimeIndex(known_at)).dropna().sort_index()
    s = s[~s.index.duplicated(keep="last")]
    if s.empty:
        return np.full(len(grid), np.nan)
    pos = s.index.searchsorted(grid + bar, side="right") - 1
    vals = s.to_numpy()
    return np.where(pos >= 0, vals[np.maximum(pos, 0)], np.nan)
