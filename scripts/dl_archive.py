"""Resumable downloader for the public Binance archive (data.binance.vision).

Free, no key, no request-weight limits (it is a file bucket, not the trading API).
Files are stored exactly as published under data/archive/<bucket path>; a file that
already exists with the listed size is skipped, so the script can be re-run after a
power cut and only fetches what is missing.

Usage examples:
  python scripts/dl_archive.py --kind kl1d --symbols ALL
  python scripts/dl_archive.py --kind kl5m --symbols-file data/meta/universe.txt
Kinds: kl1d kl5m kl1h funding metrics prem1h spot1h
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import os
import re
import sys
import threading
import time
import zipfile
from pathlib import Path

import requests

BUCKET = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision"
FILES = "https://data.binance.vision/"
REPO = Path(__file__).resolve().parents[1]
ROOT = REPO / "data" / "archive"

# kind -> (monthly prefix template, daily prefix template or None)
KINDS = {
    "kl1d": ("data/futures/um/monthly/klines/{s}/1d/", "data/futures/um/daily/klines/{s}/1d/"),
    "kl1h": ("data/futures/um/monthly/klines/{s}/1h/", "data/futures/um/daily/klines/{s}/1h/"),
    "kl5m": ("data/futures/um/monthly/klines/{s}/5m/", "data/futures/um/daily/klines/{s}/5m/"),
    "funding": ("data/futures/um/monthly/fundingRate/{s}/", None),
    "metrics": (None, "data/futures/um/daily/metrics/{s}/"),
    "prem1h": ("data/futures/um/monthly/premiumIndexKlines/{s}/1h/", "data/futures/um/daily/premiumIndexKlines/{s}/1h/"),
    "spot1h": ("data/spot/monthly/klines/{s}/1h/", "data/spot/daily/klines/{s}/1h/"),
}

_tls = threading.local()


def session() -> requests.Session:
    s = getattr(_tls, "s", None)
    if s is None:
        s = requests.Session()
        s.headers["User-Agent"] = "research-downloader"
        _tls.s = s
    return s


def _get(url, **kw):
    last = None
    for attempt in range(6):
        try:
            r = session().get(url, timeout=90, **kw)
            if r.status_code in (200, 404):
                return r
            last = f"HTTP {r.status_code}"
        except requests.RequestException as e:  # network hiccup: wait and retry
            last = repr(e)
        time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"giving up on {url}: {last}")


def list_prefixes(prefix: str) -> list[str]:
    """Sub-folders directly under prefix."""
    out, marker = [], ""
    while True:
        r = _get(BUCKET, params={"delimiter": "/", "prefix": prefix, "marker": marker})
        t = r.text
        out += re.findall(r"<Prefix>([^<]+)</Prefix>", t)
        if "<IsTruncated>true" not in t:
            break
        m = re.search(r"<NextMarker>([^<]+)</NextMarker>", t)
        if not m:
            break
        marker = m.group(1)
    return [p for p in out if p != prefix]


def list_keys(prefix: str) -> list[tuple[str, int]]:
    """(key, size) of every .zip directly under prefix."""
    out, marker = [], ""
    while True:
        r = _get(BUCKET, params={"delimiter": "/", "prefix": prefix, "marker": marker})
        t = r.text
        keys = re.findall(r"<Key>([^<]+)</Key>.*?<Size>(\d+)</Size>", t, flags=re.S)
        out += [(k, int(sz)) for k, sz in keys if k.endswith(".zip")]
        if "<IsTruncated>true" not in t:
            break
        m = re.search(r"<NextMarker>([^<]+)</NextMarker>", t)
        marker = m.group(1) if m else (keys[-1][0] if keys else "")
        if not marker:
            break
    return out


def wanted_keys(kind: str, sym: str) -> list[tuple[str, int]]:
    """Monthly files, plus daily files for the months that have no monthly file yet."""
    mp, dp = KINDS[kind]
    keys: list[tuple[str, int]] = []
    months = set()
    if mp:
        mk = list_keys(mp.format(s=sym))
        keys += mk
        for k, _ in mk:
            m = re.search(r"-(\d{4}-\d{2})\.zip$", k)
            if m:
                months.add(m.group(1))
    if dp:
        for k, sz in list_keys(dp.format(s=sym)):
            m = re.search(r"-(\d{4}-\d{2})-\d{2}\.zip$", k)
            if m and m.group(1) not in months:
                keys.append((k, sz))
    return keys


def local_path(key: str) -> Path:
    return ROOT / key[len("data/"):]


def fetch(key: str, size: int) -> str:
    p = local_path(key)
    if p.exists() and p.stat().st_size == size:
        return "skip"
    p.parent.mkdir(parents=True, exist_ok=True)
    r = _get(FILES + key)
    if r.status_code == 404:
        return "missing"
    tmp = p.with_suffix(p.suffix + f".part{os.getpid()}")   # two downloaders may run side by side
    tmp.write_bytes(r.content)
    try:
        with zipfile.ZipFile(tmp) as z:
            if z.testzip() is not None:
                raise zipfile.BadZipFile("crc")
    except zipfile.BadZipFile:
        tmp.unlink(missing_ok=True)
        return "bad"
    tmp.replace(p)
    return "ok"


def all_um_symbols() -> list[str]:
    pre = "data/futures/um/monthly/klines/"
    return sorted(p[len(pre):].strip("/") for p in list_prefixes(pre))


def spot_name(sym: str) -> str | None:
    """Spot pair for a perp symbol: the same name, or without the 1000 / 1000000 / 1M multiplier."""
    cands = [sym]
    for pre in ("1000000", "1000", "1M"):
        if sym.startswith(pre):
            cands.append(sym[len(pre):])
    for c in cands:
        if list_keys(KINDS["spot1h"][0].format(s=c)):
            return c
    return None


def run(kind: str, symbols: list[str], workers: int) -> dict:
    t0 = time.time()
    if kind == "spot1h":
        import json
        with cf.ThreadPoolExecutor(max_workers=min(workers, 16)) as ex:
            names = list(ex.map(spot_name, symbols))
        mp = {p: sname for p, sname in zip(symbols, names) if sname}
        out = REPO / "data" / "meta" / "spot_map.json"
        old = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}
        old.update(mp)
        out.write_text(json.dumps(old, indent=0, ensure_ascii=False), encoding="utf-8")
        print(f"[spot1h] {len(mp)}/{len(symbols)} perps have a spot pair", flush=True)
        symbols = sorted(set(mp.values()))
    with cf.ThreadPoolExecutor(max_workers=min(workers, 16)) as ex:
        listings = list(ex.map(lambda s: wanted_keys(kind, s), symbols))
    todo = [(k, sz) for ks in listings for k, sz in ks]
    total_mb = sum(sz for _, sz in todo) / 1e6
    print(f"[{kind}] {len(symbols)} symbols, {len(todo)} files, {total_mb:,.0f} MB listed "
          f"({time.time() - t0:.0f}s)", flush=True)
    counts = {"ok": 0, "skip": 0, "bad": 0, "missing": 0}
    done = 0
    with cf.ThreadPoolExecutor(max_workers=workers) as ex:
        for res in ex.map(lambda a: fetch(*a), todo):
            counts[res] += 1
            done += 1
            if done % 2000 == 0:
                print(f"[{kind}] {done}/{len(todo)} {counts} {time.time() - t0:.0f}s", flush=True)
    print(f"[{kind}] DONE {counts} in {time.time() - t0:.0f}s", flush=True)
    return counts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", required=True, choices=sorted(KINDS))
    ap.add_argument("--symbols", default=None, help="comma list, or ALL (every USDT-M symbol ending in USDT)")
    ap.add_argument("--symbols-file", default=None)
    ap.add_argument("--workers", type=int, default=24)
    a = ap.parse_args()
    if a.symbols_file:
        syms = [x.strip() for x in Path(a.symbols_file).read_text(encoding="utf-8").split() if x.strip()]
    elif a.symbols == "ALL":
        syms = [s for s in all_um_symbols() if s.endswith("USDT")]
    else:
        syms = [x.strip().upper() for x in a.symbols.split(",") if x.strip()]
    c = run(a.kind, syms, a.workers)
    sys.exit(1 if c["bad"] else 0)


if __name__ == "__main__":
    main()
