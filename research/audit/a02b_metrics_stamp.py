"""AUDIT 2b: what time does a metrics snapshot really describe?  Implied price = sum_open_interest_value /
sum_open_interest of each 5-minute snapshot, compared with the 5m kline closes around its stamp. If the
snapshot were taken AFTER its stamp + 5 min, the 5-minute METRICS_LAG would let the future in.
Raw archive only, dev dates only.
Run: PYTHONUTF8=1 ./.venv/Scripts/python.exe research/audit/a02b_metrics_stamp.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import fable  # noqa: F401,E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from a02_data_timing import bars, metrics_raw  # noqa: E402

DAYS = ["2021-03-10", "2022-06-15", "2023-08-01", "2024-03-05", "2025-04-07", "2025-11-03"]


def main():
    rows = []
    for sym in ("BTCUSDT", "SOLUSDT", "LDOUSDT"):
        for d in DAYS:
            day = pd.Timestamp(d, tz="UTC")
            m = metrics_raw(sym, day)
            if m is None or not len(m):
                continue
            b = bars(sym, day - pd.Timedelta("1h"), day + pd.Timedelta("1D") + pd.Timedelta("1h")).set_index("ot")
            imp = (m["sum_open_interest_value"] / m["sum_open_interest"]).to_numpy()
            st = pd.DatetimeIndex(m["t"])
            res = {}
            for lag_min in (-10, -5, 0, 5, 10, 15):
                # price AT time stamp + lag = close of the 5m bar that closes then (opens 5 min earlier)
                key = st + pd.Timedelta(minutes=lag_min) - pd.Timedelta("5min")
                px = b["c"].reindex(key).to_numpy()
                ok = np.isfinite(px) & np.isfinite(imp)
                res[lag_min] = float(np.median(np.abs(np.log(imp[ok] / px[ok])))) * 1e4 if ok.any() else np.nan
            best = min(res, key=lambda k: res[k] if res[k] == res[k] else 9e9)
            rows.append({"sym": sym, "day": d, "n": len(m), **{f"bp@{k:+d}m": v for k, v in res.items()}, "best_lag_min": best,
                         "stamps_on_5m_grid": bool(((st - st.floor("5min")) == pd.Timedelta(0)).all())})
    df = pd.DataFrame(rows)
    pd.set_option("display.width", 250)
    print("median |log(implied price / kline close at stamp+lag)| in bp:")
    print(df.to_string(index=False))
    df.to_csv(Path(__file__).resolve().parents[2] / "results" / "audit" / "a02b_metrics_stamp.csv", index=False)


if __name__ == "__main__":
    main()
