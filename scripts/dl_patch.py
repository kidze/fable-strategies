"""Fill short holes in the archive's 5-minute candles from the exchange's own REST history.

The public archive misses a few days for some coins (2022-02-26..28 and 2022-04-01..02 for ~48 coins:
the monthly file stops early and no daily files exist). For every symbol this script finds holes of
1 hour to 10 days between two existing candles and asks /fapi/v1/klines for exactly those candles.
Result: data/patch/kl5m/<SYM>.parquet (same columns as the store); build_store.py merges it.
Any 418/429 answer stops the script at once (no retry).
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fable  # noqa: F401,E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import requests  # noqa: E402

from fable.archive import KKEEP  # noqa: E402
from fable.config import DATA, STORE  # noqa: E402

API = "https://fapi.binance.com"
PATCH = DATA / "patch" / "kl5m"
S = requests.Session()
STEP = 300_000


def get(params):
    r = S.get(API + "/fapi/v1/klines", params=params, timeout=30)
    if r.status_code in (418, 429):
        raise SystemExit(f"STOP: Binance answered {r.status_code} (rate limit / ban). Nothing retried.")
    if r.status_code == 400:
        return None, 0                     # symbol no longer served
    r.raise_for_status()
    return r.json(), int(r.headers.get("x-mbx-used-weight-1m", "0"))


def main():
    PATCH.mkdir(parents=True, exist_ok=True)
    files = sorted((STORE / "kl5m").glob("*.parquet"))
    n_holes = n_bars = n_req = 0
    for fp in files:
        sym = fp.stem
        t = pd.read_parquet(fp, columns=["open_time"])["open_time"].to_numpy()
        d = np.diff(t)
        idx = np.flatnonzero((d >= 12 * STEP) & (d <= 10 * 86_400_000))
        if len(idx) == 0:
            continue
        rows = []
        for i in idx:
            lo, hi = int(t[i]) + STEP, int(t[i + 1]) - STEP
            n_holes += 1
            start = lo
            while start <= hi:
                js, used = get({"symbol": sym, "interval": "5m", "startTime": start, "endTime": hi, "limit": 1000})
                n_req += 1
                if used > 1500:
                    time.sleep(20)
                if not js:
                    break
                rows.extend(js)
                start = int(js[-1][0]) + STEP
                if len(js) < 1000:
                    break
                time.sleep(0.05)
        if rows:
            a = np.array(rows, dtype=object)
            df = pd.DataFrame({"open_time": a[:, 0].astype("int64"), "open": a[:, 1], "high": a[:, 2], "low": a[:, 3],
                               "close": a[:, 4], "volume": a[:, 5], "quote_volume": a[:, 7], "count": a[:, 8],
                               "taker_buy_volume": a[:, 9], "taker_buy_quote_volume": a[:, 10]})
            for c in df.columns[1:]:
                df[c] = df[c].astype("float64")
            df = df[KKEEP].drop_duplicates("open_time").sort_values("open_time")
            df.to_parquet(PATCH / f"{sym}.parquet", index=False)
            n_bars += len(df)
            print(f"  {sym}: {len(idx)} hole(s), +{len(df)} candles", flush=True)
        time.sleep(0.05)
    print(f"holes {n_holes}, requests {n_req}, candles recovered {n_bars}")


if __name__ == "__main__":
    main()
