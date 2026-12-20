"""Independent reference calculator (slow, plain Python, BROKER-STYLE accounting).

The engine keeps cash and marks contracts. This one keeps, per coin, contracts + average entry price,
books realized P&L when a position shrinks or flips, and computes
    NAV = capital + realized P&L + unrealized P&L - fees - funding.
Same trading rules as the engine (see engine.py docstring); a different money formula. The two must
agree to rounding on every mark.
Ported from kidze-opus r2 (opus/reference.py).
"""
from __future__ import annotations

import math


def reference_nav(close, valid, w, fund, force, k0, k1, capital, fee, max_gross):
    """close/valid/w/fund: lists of lists [bar][coin]; force: list[bool]. Returns list of NAV marks
    (first = capital at the account open, then one per bar close k0..k1)."""
    m = len(close[0])
    qty = [0.0] * m        # signed contracts
    avg = [0.0] * m        # average entry price of the open contracts
    realized = 0.0
    fees = 0.0
    funding = 0.0
    implemented = [0.0] * m
    marks = [capital]
    dead = False

    def nav_at(k):
        unreal = 0.0
        for c in range(m):
            if qty[c] != 0.0:
                unreal += qty[c] * (close[k][c] - avg[c])
        return capital + realized + unreal - fees - funding

    for k in range(k0 - 1, k1 + 1):
        if dead:
            marks.append(0.0)
            continue
        if k >= k0:
            for c in range(m):
                if qty[c] != 0.0 and fund[k][c] != 0.0:
                    funding += qty[c] * close[k][c] * fund[k][c]
            v = nav_at(k)
            if v <= 0.0:
                dead = True
                marks.append(0.0)
                continue
        else:
            v = capital
        if k < k1:
            listed = [not math.isnan(close[k][c]) for c in range(m)]
            targets = [w[k][c] if listed[c] else 0.0 for c in range(m)]
            total = 0.0
            for t in targets:   # plain left-to-right sum, the engine's order (Python's sum() is compensated)
                total += abs(t)
            if total > max_gross:
                targets = [t * (max_gross / total) for t in targets]
            for c in range(m):
                if not listed[c]:
                    continue
                changed = targets[c] != implemented[c]
                forced = force[k] and (targets[c] != 0.0 or qty[c] != 0.0)
                if not (changed or forced) or not valid[k][c]:
                    continue
                px = close[k][c]
                new_q = targets[c] * v / px
                d = new_q - qty[c]
                if d != 0.0:
                    fees += fee * abs(d) * px
                    old = qty[c]
                    if old == 0.0 or (old > 0) == (d > 0):
                        # opening or adding in the same direction: new average price
                        tot = old + d
                        avg[c] = (avg[c] * old + px * d) / tot if tot != 0.0 else 0.0
                    else:
                        # reducing, closing or flipping
                        closed = min(abs(d), abs(old))
                        sgn = 1.0 if old > 0 else -1.0
                        realized += sgn * closed * (px - avg[c])
                        if abs(d) > abs(old):
                            avg[c] = px  # flipped: the remainder opens at this price
                        elif abs(d) == abs(old):
                            avg[c] = 0.0
                    qty[c] = new_q
                implemented[c] = targets[c]
        if k >= k0:
            marks.append(nav_at(k))
    return marks
