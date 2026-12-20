"""Archive zips (+ the live-API tail in data/tail) -> one parquet per symbol and kind in data/store.

  python scripts/build_store.py --kinds kl5m,funding            (all crypto symbols)
  python scripts/build_store.py --kinds metrics,prem1h,spot1h   (symbols that have those files)
Re-running rebuilds the listed kinds (cheap: a few minutes).
"""
import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fable  # noqa: F401,E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from fable import archive as A  # noqa: E402
from fable.config import ARCHIVE, DATA, META, STORE  # noqa: E402

TAIL = DATA / "tail"


def _tail(kind: str, sym: str) -> pd.DataFrame | None:
    p = TAIL / kind / f"{sym}.parquet"
    return pd.read_parquet(p) if p.exists() else None


def _patch(kind: str, sym: str) -> pd.DataFrame | None:
    p = DATA / "patch" / kind / f"{sym}.parquet"
    return pd.read_parquet(p) if p.exists() else None


def build(args):
    kind, sym = args
    out = STORE / kind / f"{sym}.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    if kind == "kl5m":
        df = A.read_klines(sym, "5m")
        extra = [x for x in (_tail("kl5m", sym), _patch("kl5m", sym)) if x is not None and len(x)]
        if extra:      # live-API tail + candles that fill holes of the archive (scripts/dl_patch.py); the archive wins
            df = pd.concat([df] + [x[df.columns] for x in extra], ignore_index=True)
            df = df.sort_values("open_time", kind="stable").drop_duplicates("open_time", keep="first").reset_index(drop=True)
        if df.empty:
            return kind, sym, 0, None
        df["open_time"] = df["open_time"].astype("int64")
        for c in df.columns[1:]:
            df[c] = df[c].astype("float64")
        df.to_parquet(out, index=False)
        return kind, sym, len(df), int(df["open_time"].iloc[-1])
    if kind == "funding":
        df = A.read_funding(sym)
        t = _tail("funding", sym)
        if t is not None and len(t):
            df = pd.concat([df, t[df.columns]], ignore_index=True)
            # the archive and the API stamp the same settlement a few ms apart: dedupe on the rounded minute
            df["_m"] = (df["calc_time"] // 60000)
            df = df.sort_values("calc_time").drop_duplicates("_m", keep="first").drop(columns="_m").reset_index(drop=True)
        if df.empty:
            return kind, sym, 0, None
        df.to_parquet(out, index=False)
        return kind, sym, len(df), int(df["calc_time"].iloc[-1])
    if kind == "metrics":
        df = A.read_metrics(sym)
        if df.empty:
            return kind, sym, 0, None
        df.to_parquet(out, index=False)
        return kind, sym, len(df), int(df["time"].iloc[-1].value // 10**6)
    if kind == "prem1h":
        df = A.read_premium(sym, "1h")
        if df.empty:
            return kind, sym, 0, None
        df.to_parquet(out, index=False)
        return kind, sym, len(df), int(df["open_time"].iloc[-1])
    if kind == "spot1h":
        mp = json.loads((META / "spot_map.json").read_text(encoding="utf-8"))
        sp = mp.get(sym)
        if not sp:
            return kind, sym, 0, None
        df = A.read_klines(sp, "1h", market="spot")
        if df.empty:
            return kind, sym, 0, None
        mult = 1.0
        for pre, m in (("1000000", 1e6), ("1000", 1e3), ("1M", 1e6)):
            if sym.startswith(pre) and not sp.startswith(pre):
                mult = m
                break
        for c in ("open", "high", "low", "close"):
            df[c] = df[c] * mult        # same price scale as the perp
        df.to_parquet(out, index=False)
        return kind, sym, len(df), int(df["open_time"].iloc[-1])
    raise ValueError(kind)


def symbols_for(kind: str) -> list[str]:
    if kind in ("kl5m", "funding"):
        return [s for s in (META / "crypto_symbols.txt").read_text(encoding="utf-8").split() if s]
    if kind == "metrics":
        d = ARCHIVE / "futures/um/daily/metrics"
    elif kind == "prem1h":
        d = ARCHIVE / "futures/um/monthly/premiumIndexKlines"
    else:
        return sorted(json.loads((META / "spot_map.json").read_text(encoding="utf-8")))
    return sorted(p.name for p in d.iterdir() if p.is_dir()) if d.exists() else []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kinds", default="kl5m,funding")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    for kind in a.kinds.split(","):
        syms = symbols_for(kind)
        with ProcessPoolExecutor(max_workers=a.workers) as ex:
            res = list(ex.map(build, [(kind, s) for s in syms], chunksize=4))
        ok = [r for r in res if r[2] > 0]
        rows = sum(r[2] for r in ok)
        last = max((r[3] for r in ok), default=None)
        print(f"[{kind}] {len(ok)}/{len(syms)} symbols, {rows:,} rows, newest stamp "
              f"{pd.to_datetime(last, unit='ms', utc=True) if last else None}", flush=True)


if __name__ == "__main__":
    main()
