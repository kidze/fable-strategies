from h0lib import *
cs = ever_top(30)
p = hp(["liq_rank","fund_charge"], cs, start="2020-11-01")
print(p.close.shape)
cases = []
for rk in (10, 20, 30):
    cases.append((f"coin rk{rk} hold23 g1", dict(rk=rk, hold=23)))
for z in (0.5, 1.0):
    cases.append((f"coin rk20 z>={z} hold23 g1", dict(rk=20, hold=23, zthr=z)))
for h in (8, 12, 16, 20):
    cases.append((f"coin rk20 hold{h} g1", dict(rk=20, hold=h)))
cases.append(("basket rk20 hold23 g1", dict(rk=20, hold=23, mode="basket")))
cases.append(("basket rk10 hold23 g1", dict(rk=10, hold=23, mode="basket")))
for nm, kw in cases:
    w = hour0_weights(p, **kw)
    res, m = run(w, p)
    print(line(nm, m), flush=True)
