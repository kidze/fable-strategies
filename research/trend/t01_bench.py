from lib import *
p = load()
rows = []
w = pd.DataFrame(0.0, index=p.index, columns=p.coins); w["btc"] = 1.0
r = row(w, p, "BTC b&h (1D resize)"); rows.append(r)
u = universe(p, 30, 30)
ew = u.astype(float).div(u.sum(axis=1).replace(0, np.nan), axis=0).fillna(0.0)
for reb in ("30D", "1D"):
    dayn = ((p.index + pd.Timedelta("1D") - pd.Timestamp("1970-01-01", tz="UTC")) // pd.Timedelta("1D")) % 30 == 0
    W = ew.where(pd.Series(dayn, index=p.index), np.nan, axis=0).ffill().fillna(0.0)
    rr = row(W if reb=="30D" else ew, p, f"EW top30 resize {reb}"); 
    if reb=="30D":
        r2 = run(W, p, reb="30D"); m=r2.metrics(); rr.update(cagr=m["cagr"],dd=m["max_dd"],cal=m["calmar"],sh=m["sharpe"],turn=m["turnover_per_year"],_r=r2)
        rr.update({("y"+k[2:]):v for k,v in m["per_year"].items()})
    rows.append(rr)
print(tab(rows))
rows[0]["_r"].nav.to_pickle("C:/fable-strategies/results/trend/bench_btc_nav.pkl")
rows[1]["_r"].nav.to_pickle("C:/fable-strategies/results/trend/bench_ew30_nav.pkl")
