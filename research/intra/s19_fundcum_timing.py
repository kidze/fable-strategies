from common import *
p = hp(["fund_charge","fund_cum","fund_last","fund_ph","prem_avg","prem"], ["btc","eth","myx","1000pepe"], start="2023-01-01")
for c in ("btc","myx"):
    fc = p.f["fund_charge"][c]; cum = p.fund_cum[c]; fl = p.fund_last[c]
    d = pd.DataFrame({"fc": fc, "dcum": cum.diff(), "fl": fl, "fph": p.fund_ph[c], "prem": p.prem[c], "pa": p.prem_avg[c]})
    ch = d[(d.fc != 0) | (d.dcum.abs() > 0)]
    print(c); print(ch.head(12))
    a = (d.fc != 0); b = (d.dcum.fillna(0).abs() > 0)
    print("fc nonzero rows", a.sum(), "dcum nonzero", b.sum(), "same row", (a & b).sum(), "dcum one row after fc", (a.shift(1).fillna(False) & b).sum())
