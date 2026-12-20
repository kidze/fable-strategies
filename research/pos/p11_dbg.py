import sys; sys.path.insert(0, "research/pos")
from lib import *
from fable.checks import load_strategy
from fable.engine import align_weights
p = load()
mod = load_strategy("strategies/pos_flow_crowd.py")
W = mod.make_weights(p)
r1 = score_book(W, p, start=START, label="file")
# p08 style
u = uni(p, 100); R = lambda f: xrank(f, u)
imb = 2 * p.tbq / p.qvol.replace(0, np.nan) - 1
lvl = imb.rolling(30, min_periods=15).mean(); abn = lvl - imb.rolling(180, min_periods=60).mean()
fc = p.fund_cum.ffill(); carry = -(fc - fc.shift(7)) / 7
flow = combo([R(lvl), R(abn), R(carry)])
lg = lambda x: np.log(x.where(x > 0))
cr = combo([R(lg(getattr(p, f)).rolling(7, min_periods=3).mean()) for f in ("glob_acct_lsr", "top_acct_lsr", "top_pos_lsr")])
r2 = book(combo([flow, -cr], [1, .25]), p, label="p08 style")
r3 = book(combo([flow, -cr], [1, .25], need_all=False), p, label="p08 need_all False")
fade = -combo([R(lg(getattr(p, f)).rolling(7, min_periods=3).mean()) for f in ("glob_acct_lsr", "top_acct_lsr", "top_pos_lsr")], need_all=False)
r4 = book(combo([flow, fade], [1, .25], need_all=False), p, label="fade need_all False both")
print(table([r1, r2, r3, r4])[COLS].round(3).to_string())
print((W - tranche(slots(combo([flow, -cr], [1, .25]), k=20, min_n=30), 7)).abs().sum().sum())
