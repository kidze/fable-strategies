import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import fable, time
from fable.data import load_d1x
from fable.checks import validate
p = load_d1x(dev=True)
t = time.time()
card = validate("strategies/ml_ridge.py", p)
print("secs", time.time() - t)
