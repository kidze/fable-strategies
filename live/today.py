"""Today's target book for one or more DAILY strategy files, straight from Binance's public REST API.

  python live/today.py --equity 2000 --book strategies/<file>.py:1.0 [--book other.py:0.5] [--save]

What it does (no API key, read-only, about 600 light requests, well inside the public rate limit):
  1. lists the tradable USDT crypto perps,
  2. pulls 400 completed daily candles per symbol (with taker-buy volume) and 40 days of funding,
  3. builds the same daily panel the research used (fields close/open/high/low/volume/qvol/trades/tbq/
     valid/liq_rank/fund_cum), up to the last 00:00 UTC close,
  4. runs each strategy file's make_weights on it, takes the last row (the book decided at that close),
     multiplies by its scale, adds the books up,
  5. prints coin / side / weight / dollars for --equity and the change against the previous saved book.

It never places an order. Any 418/429 answer stops it at once (no retry).
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fable  # noqa: F401,E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import requests  # noqa: E402

from fable.checks import load_strategy  # noqa: E402
from fable.config import REPO, sym_to_coin  # noqa: E402
from fable.data import liq_rank_at_close  # noqa: E402
from fable.engine import align_weights  # noqa: E402
from fable.panel import Panel  # noqa: E402

API = "https://fapi.binance.com"
S = requests.Session()
# not crypto price risk (stablecoins, gold, indices): same exclusions as the research universe
EXCLUDE = {"USDCUSDT", "PAXGUSDT", "XAUTUSDT", "BTCDOMUSDT", "DEFIUSDT", "FOOTBALLUSDT", "BLUEBIRDUSDT", "USDEXUSDT",
           "FRAXUSDT", "BUSDT", "FDUSDUSDT", "TUSDUSDT", "USDPUSDT", "DAIUSDT", "USDEUSDT", "USD1USDT", "PYUSDUSDT"}
BOOKS = REPO / "live" / "books"
DAY = pd.Timedelta("1D")


def get(path, params=None):
    r = S.get(API + path, params=params or {}, timeout=30)
    if r.status_code in (418, 429):
        raise SystemExit(f"STOP: Binance answered {r.status_code} on {path} (rate limit / ban). Nothing retried.")
    r.raise_for_status()
    return r.json(), int(r.headers.get("x-mbx-used-weight-1m", "0"))


def symbols() -> list[str]:
    info, _ = get("/fapi/v1/exchangeInfo")
    out = []
    for s in info["symbols"]:
        if (s.get("contractType") == "PERPETUAL" and s.get("quoteAsset") == "USDT" and s.get("status") == "TRADING"
                and s.get("underlyingType") == "COIN" and s["symbol"] not in EXCLUDE):
            out.append(s["symbol"])
    return sorted(out)


def candles(syms: list[str], now: pd.Timestamp, limit: int = 400) -> dict[str, pd.DataFrame]:
    per = {}
    for i, s in enumerate(syms):
        rows, used = get("/fapi/v1/klines", {"symbol": s, "interval": "1d", "limit": limit})
        if used > 1800:
            time.sleep(15)
        if not rows:
            continue
        a = np.array(rows, dtype=object)
        df = pd.DataFrame({"open": a[:, 1], "high": a[:, 2], "low": a[:, 3], "close": a[:, 4], "volume": a[:, 5],
                           "qvol": a[:, 7], "trades": a[:, 8], "tbq": a[:, 10]}).astype("float64")
        df.index = pd.to_datetime(a[:, 0].astype("int64"), unit="ms", utc=True)
        df = df[df.index + DAY <= now]                       # completed days only
        if len(df):
            per[sym_to_coin(s)] = df
        if (i + 1) % 100 == 0:
            print(f"  candles {i + 1}/{len(syms)} (used weight {used})", flush=True)
        time.sleep(0.03)
    return per


def funding(now: pd.Timestamp, days: int = 40) -> pd.DataFrame:
    """Every settlement of every symbol in the last `days` days (paged, oldest first)."""
    start = int((now - pd.Timedelta(days=days)).timestamp() * 1000)
    out = []
    while True:
        rows, _ = get("/fapi/v1/fundingRate", {"startTime": start, "limit": 1000})
        if not rows:
            break
        out.extend(rows)
        last = int(rows[-1]["fundingTime"])
        if len(rows) < 1000:
            break
        # Hundreds of symbols settle in the same millisecond, so a page of 1000 usually ends in the middle
        # of one settlement. The next page starts AT that time again (duplicates are dropped below);
        # starting after it would silently lose the rest of that settlement.
        start = last if last > start else start + 1
        time.sleep(0.7)                                       # this endpoint allows 500 calls / 5 min
    f = pd.DataFrame(out)
    f["time"] = pd.to_datetime(f["fundingTime"].astype("int64"), unit="ms", utc=True).dt.round("1min")
    f["rate"] = f["fundingRate"].astype("float64")
    f = f.drop_duplicates(["symbol", "fundingTime"])
    return f[["symbol", "time", "rate"]]


def build_panel(now: pd.Timestamp):
    syms = symbols()
    print(f"{len(syms)} tradable crypto perps", flush=True)
    per = candles(syms, now)
    last_day = max(d.index[-1] for d in per.values())
    grid = pd.date_range(min(d.index[0] for d in per.values()), last_day, freq="1D", tz="UTC")
    raw = {f: pd.DataFrame({c: d[f] for c, d in per.items()}).reindex(grid) for f in
           ("open", "high", "low", "close", "volume", "qvol", "trades", "tbq")}
    present = raw["close"].notna() & (raw["trades"] > 0)       # a zero-trade candle is not a bar
    listed = present.cummax()
    close = raw["close"].where(present).ffill().where(listed)
    fr = {"close": close, "valid": present & listed}
    for f in ("open", "high", "low"):
        fr[f] = raw[f].where(present, close)
    for f in ("volume", "qvol", "trades", "tbq"):
        fr[f] = raw[f].where(present, 0.0).where(listed)
    fr["liq_rank"] = liq_rank_at_close(fr["qvol"], fr["valid"])
    # funding known at each daily close: a settlement counts for the first day whose close is later than
    # its timestamp + 1 minute (so the one stamped exactly at 00:00 belongs to the next day), as in research
    f = funding(now)
    f["coin"] = f["symbol"].map(sym_to_coin)
    f = f[f["coin"].isin(close.columns)]
    known_day = (f["time"] + pd.Timedelta("1min")).dt.ceil("1D") - DAY
    daily = f.assign(day=known_day).groupby(["day", "coin"])["rate"].sum().unstack("coin")
    daily = daily.reindex(grid).reindex(columns=close.columns)
    first = daily.first_valid_index()
    cum = daily.fillna(0.0).cumsum()
    cum[grid < first] = np.nan                                 # no funding history that far back
    fr["fund_cum"] = cum.where(listed)
    fr["fund_charge"] = daily.fillna(0.0)
    return Panel(fr, "1D"), last_day


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--book", action="append", required=True, help="strategy file[:scale], repeatable")
    ap.add_argument("--equity", type=float, default=1000.0)
    ap.add_argument("--save", action="store_true", help="write live/books/<date>.json (the next run shows changes against it)")
    a = ap.parse_args()
    now = pd.Timestamp.now(tz="UTC")
    panel, last_day = build_panel(now)
    decided = last_day + DAY
    total = pd.Series(0.0, index=panel.coins)
    for spec in a.book:
        path, _, sc = spec.partition(":")
        mod = load_strategy(REPO / path if not Path(path).is_absolute() else path)
        if getattr(mod, "BAR", "1D") != "1D":
            raise SystemExit(f"{path}: this tool runs daily strategies only")
        w = align_weights(mod.make_weights(panel), panel).iloc[-1] * float(sc or 1.0)
        print(f"{mod.NAME}: scale {float(sc or 1.0):g}, gross {w.abs().sum():.2f}, {int((w > 0).sum())} longs, {int((w < 0).sum())} shorts")
        total = total.add(w, fill_value=0.0)
    book = total[total.abs() > 1e-9].sort_values(ascending=False)
    prev_file = sorted(BOOKS.glob("*.json"))[-1] if BOOKS.exists() and list(BOOKS.glob("*.json")) else None
    prev = pd.Series(json.loads(prev_file.read_text())["weights"]) if prev_file else pd.Series(dtype=float)
    px = panel.close.iloc[-1]
    print(f"\nBOOK decided at the {decided:%Y-%m-%d %H:%M} UTC close | account {a.equity:,.0f} | gross {book.abs().sum():.2f} "
          f"| net {book.sum():+.2f}" + (f" | changes vs {prev_file.stem}" if prev_file else ""))
    print(f"{'coin':14s}{'side':>6s}{'weight':>9s}{'dollars':>10s}{'price':>14s}{'change':>9s}")
    for c in book.index.union(prev.index[prev.abs() > 1e-9]).unique():
        w = float(book.get(c, 0.0))
        d = w - float(prev.get(c, 0.0))
        side = "LONG" if w > 0 else "SHORT" if w < 0 else "close"
        print(f"{c:14s}{side:>6s}{w:>+9.2%}{w * a.equity:>+10.0f}{px.get(c, float('nan')):>14.6g}{(f'{d:+.2%}' if prev_file else ''):>9s}")
    if a.save:
        BOOKS.mkdir(parents=True, exist_ok=True)
        out = BOOKS / f"{decided:%Y-%m-%d}.json"
        out.write_text(json.dumps({"decided_at": str(decided), "books": a.book, "weights": {k: float(v) for k, v in book.items()}}, indent=1))
        print("saved", out)


if __name__ == "__main__":
    main()
