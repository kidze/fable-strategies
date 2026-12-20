import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import fable
import time
from fable.data import load_d1x
from fable.xs import universe
t=time.time()
p = load_d1x(dev=True)
print(time.time()-t, p.index[0], p.index[-1], len(p.coins))
print(list(p.f.keys()))
u=universe(p,100,30)
print(u.sum(axis=1).describe())
print(p.f["close"].shape)
