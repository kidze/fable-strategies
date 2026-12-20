"""Daily candles of EVERY crypto perp -> (1) a daily research panel, (2) the liquidity ranking that
defines the tradable universe at each date, (3) the list of symbols whose 5-minute data is worth
downloading (ever in the top TOPK by past volume).

Point-in-time: the rank used on day D is built from the 30 days BEFORE D only (median daily quote
volume, at least 20 days listed). Delisted coins stay in (no survivorship bias).
"""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fable  # noqa: F401,E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from fable.archive import read_klines  # noqa: E402
from fable.config import META, STORE, sym_to_coin  # noqa: E402

TOPK = 50
FIELDS = ["open", "high", "low", "close", "volume", "quote_volume", "count", "taker_buy_quote_volume"]


def one(sym):
    df = read_klines(sym, "1d")
    if df.empty:
        return sym, None
    df.index = pd.to_datetime(df["open_time"], unit="ms", utc=True)
    return sym, df[FIELDS]


def main():
    syms = [s for s in (META / "crypto_symbols.txt").read_text(encoding="utf-8").split() if s]
    with ProcessPoolExecutor(max_workers=6) as ex:
        res = dict(ex.map(one, syms, chunksize=8))
    res = {s: d for s, d in res.items() if d is not None and len(d)}
    print(f"{len(res)} symbols with daily data")
    idx = pd.date_range(min(d.index[0] for d in res.values()), max(d.index[-1] for d in res.values()), freq="1D", tz="UTC")
    out = STORE / "d1"
    out.mkdir(parents=True, exist_ok=True)
    wide = {}
    for f in FIELDS:
        w = pd.DataFrame({sym_to_coin(s): d[f] for s, d in res.items()}).reindex(idx)
        w.index.name = "open_time"
        wide[f] = w
        w.to_parquet(out / f"{f}.parquet")
    qv = wide["quote_volume"]
    med = qv.rolling(30, min_periods=20).median().shift(1)      # known at the start of day D
    last_seen = qv.notna()
    alive = last_seen.rolling(3, min_periods=1).max().shift(1).fillna(0).astype(bool)   # traded in the 3 days before D
    med = med.where(alive)
    rank = med.rank(axis=1, ascending=False, method="first")
    rank.to_parquet(META / "liq_rank_full.parquet")
    med.to_parquet(META / "liq_med30_full.parquet")
    ever = {}
    for k in (20, 30, 50, 80):
        ever[k] = sorted(rank.columns[(rank <= k).any(axis=0)])
        print(f"ever in top {k}: {len(ever[k])} coins")
    tier_b = ever[TOPK]
    (META / "tierB.txt").write_text("\n".join(c.upper() + "USDT" for c in tier_b) + "\n", encoding="utf-8")
    # how long coins stay in the top 50, and what the 50th coin trades per day over time
    days_in = (rank <= TOPK).sum()
    print("days in top50, quantiles:", days_in[days_in > 0].quantile([0.1, 0.25, 0.5, 0.75, 0.9]).round(0).to_dict())
    edge = med.where(rank == TOPK).max(axis=1).resample("YS").median() / 1e6
    print("median daily $M of the 50th coin by year:", edge.round(1).to_dict())
    n_el = rank.notna().sum(axis=1).resample("YS").median()
    print("eligible coins by year:", n_el.to_dict())
    print("last daily bar:", idx[-1])


if __name__ == "__main__":
    main()
