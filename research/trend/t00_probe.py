from lib import *
p = load()
f = p.fund_charge["btc"]
print(f.loc["2021":].groupby(f.loc["2021":].index.year).sum())
print(f.loc["2021"].describe())
r=backtest(pd.DataFrame({"btc":1.0},index=p.index).reindex(columns=p.coins).fillna(0.0),p,start="2021-01-01",funding=False)
print(r.nav.resample("QE").last().round(0).tolist()[:8])
