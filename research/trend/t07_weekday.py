from lib import *
from fable.xs import every
p = load()
base = dict(top=30, kind="ret", mode="bear", looks=(10,20,30,50), br=0.4, bandtol=0.005)
rows = []
for top in (30, 50):
    W0 = build(p, **{**base, "top": top})
    for off in range(7):
        keep = (np.arange(len(W0)) % 7) == off
        # close time of the row that is kept: weekday of (open + 1D)
        wd = (W0.index[keep][5] + pd.Timedelta("1D")).day_name()
        rows.append(row(every(W0, 7, off), p, f"top{top} weekly set on {wd[:3]} 00:00 UTC (off {off})", full=True))
bump(len(rows))
T = tab(rows); print(T.drop(columns=["top5","long","short","gross"]))
