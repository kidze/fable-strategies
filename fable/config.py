"""Fixed constants. Changing H or the cost model after the freeze voids the holdout.

Dates are counted from T, the end of the newest data (owner's standing rule). T is written by
the data build into data/meta/T.json. The holdout is the last 12 months: bars that OPEN on or
after H are sealed until docs/FREEZE.json exists (see fable.data.load).
"""
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
DATA = REPO / "data"
ARCHIVE = DATA / "archive"      # zips exactly as published by Binance
STORE = DATA / "store"          # parsed per-symbol parquet, FULL history (organizer only)
DEV = DATA / "dev"              # panels cut at H: the only thing research code reads
SEALED = DATA / "sealed"        # panels with the holdout; readable only after the freeze
META = DATA / "meta"
FREEZE_FILE = REPO / "docs" / "FREEZE.json"

BAR5 = pd.Timedelta("5min")
H = pd.Timestamp("2025-12-20 00:00", tz="UTC")          # holdout starts (last 12 months before T)
DEV_START = pd.Timestamp("2021-01-01 00:00", tz="UTC")  # scoring window opens (earlier data = warm-up)
LATE_STARTS = tuple(pd.Timestamp(s, tz="UTC") for s in ("2022-01-01", "2023-01-01", "2024-01-01", "2025-01-01"))

START_CAPITAL = 100_000.0
FEE_PER_SIDE = 0.0010      # 10 bps of traded notional on every buy and every sell (fee + slippage)
FEE_STRESS = 0.0020        # stress test: double cost
MAX_GROSS = 5.0            # hard cap on sum(|weights|)
G1_DD = -0.35              # owner's gate: any peak-to-trough of -35% or worse fails
FUNDING_LAG = pd.Timedelta("1min")    # a settled funding rate is a usable signal 1 minute after settlement
METRICS_LAG = pd.Timedelta("5min")    # positioning snapshots (open interest, long/short) usable 5 minutes after their stamp


def sym_to_coin(sym: str) -> str:
    """BTCUSDT -> btc (the naming used by kidze-opus / kidze-desk)."""
    return sym[:-4].lower() if sym.endswith("USDT") else sym.lower()


def coin_to_sym(coin: str) -> str:
    return coin.upper() + "USDT"
