"""Top up the newest bars from the live Binance futures API (public endpoints, no key):
5-minute candles and funding settlements after the last archive file, for symbols still trading.

Polite by construction (this PC's paper engines share the address's request budget):
  - candles: one request per symbol (weight 5), paused whenever the exchange reports > 900 used weight
    in the current minute (limit 2,400);
  - funding: one request per 0.8 s (limit 500 per 5 minutes);
  - any 418/429 answer stops the script at once (no retry).
Writes data/tail/kl5m/<SYM>.parquet, data/tail/funding/<SYM>.parquet and data/meta/T.json.
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fable  # noqa: F401,E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
import requests  # noqa: E402

from fable.archive import KKEEP  # noqa: E402
from fable.config import DATA, META, STORE  # noqa: E402

API = "https://fapi.binance.com"
TAIL = DATA / "tail"
S = requests.Session()


def get(path, params):
    r = S.get(API + path, params=params, timeout=30)
    if r.status_code in (418, 429):
        raise SystemExit(f"STOP: Binance answered {r.status_code} on {path} (rate limit / ban). Nothing retried.")
    r.raise_for_status()
    used = int(r.headers.get("x-mbx-used-weight-1m", "0"))
    return r.json(), used


def last_stamp(kind, sym, col):
    p = STORE / kind / f"{sym}.parquet"
    if not p.exists():
        return None
    t = pq.read_table(p, columns=[col]).column(0)
    return int(t[len(t) - 1].as_py())


def main():
    info = json.loads((META / "exchangeInfo.json").read_text(encoding="utf-8"))
    live = {s["symbol"] for s in info["symbols"] if s["status"] == "TRADING"}
    syms = [s for s in (META / "crypto_symbols.txt").read_text(encoding="utf-8").split() if s in live]
    (TAIL / "kl5m").mkdir(parents=True, exist_ok=True)
    (TAIL / "funding").mkdir(parents=True, exist_ok=True)
    now_ms = int(time.time() * 1000)
    print(f"{len(syms)} live crypto symbols; now {pd.to_datetime(now_ms, unit='ms', utc=True)}", flush=True)
    n_bars = 0
    last_closed = {}
    for i, sym in enumerate(syms):
        last = last_stamp("kl5m", sym, "open_time")
        if last is None:
            continue
        rows = []
        start = last + 300_000
        while True:
            js, used = get("/fapi/v1/klines", {"symbol": sym, "interval": "5m", "startTime": start, "limit": 1000})
            rows += js
            if used > 900:
                time.sleep(20)
            if len(js) < 1000:
                break
            start = js[-1][0] + 300_000
        df = pd.DataFrame(rows, columns=["open_time", "open", "high", "low", "close", "volume", "close_time",
                                         "quote_volume", "count", "taker_buy_volume", "taker_buy_quote_volume", "ignore"])
        if len(df):
            df = df[df["close_time"].astype("int64") < now_ms]          # closed bars only
            df = df[KKEEP].astype({c: "float64" for c in KKEEP[1:]}).astype({"open_time": "int64"})
            df.to_parquet(TAIL / "kl5m" / f"{sym}.parquet", index=False)
            n_bars += len(df)
            if len(df):
                last_closed[sym] = int(df["open_time"].iloc[-1]) + 300_000
        if (i + 1) % 100 == 0:
            print(f"  candles {i + 1}/{len(syms)} (+{n_bars} bars, used weight {used})", flush=True)
        time.sleep(0.05)
    print(f"candles done: +{n_bars} bars", flush=True)
    n_f = 0
    for i, sym in enumerate(syms):
        last = last_stamp("funding", sym, "calc_time")
        start = (last + 1) if last is not None else None
        params = {"symbol": sym, "limit": 1000}
        if start:
            params["startTime"] = start
        js, used = get("/fapi/v1/fundingRate", params)
        if js:
            f = pd.DataFrame({"calc_time": [int(x["fundingTime"]) for x in js], "funding_interval_hours": 0,
                              "last_funding_rate": [float(x["fundingRate"]) for x in js]})
            f.to_parquet(TAIL / "funding" / f"{sym}.parquet", index=False)
            n_f += len(f)
        if (i + 1) % 100 == 0:
            print(f"  funding {i + 1}/{len(syms)} (+{n_f} settlements)", flush=True)
        time.sleep(0.8)
    print(f"funding done: +{n_f} settlements", flush=True)
    majors = [s for s in ("BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "ADAUSDT", "DOGEUSDT") if s in last_closed]
    T = min(last_closed[s] for s in majors)
    (META / "T.json").write_text(json.dumps({"T": str(pd.to_datetime(T, unit="ms", utc=True)),
                                             "downloaded_at": str(pd.to_datetime(now_ms, unit="ms", utc=True))}, indent=1))
    print("T =", pd.to_datetime(T, unit="ms", utc=True), flush=True)


if __name__ == "__main__":
    main()
