import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2])); sys.path.insert(0, str(Path(__file__).parent))
import fable, time, numpy as np, pandas as pd
from fable.data import load_d1x
from feats import build
p = load_d1x(dev=True)
t = time.time()
X, names, fam, u, coins = build(p, with_pos=True)
print(X.shape, time.time() - t, X.nbytes / 1e6)
print(len(names), names)
np.savez_compressed("results/ml/feats_d1.npz", X=X, names=np.array(names), fam=np.array(fam), coins=coins,
                    index=p.index.values.astype("datetime64[ns]"))
miss = np.isnan(X).mean(axis=(0, 1))
print(pd.Series(miss, index=names).round(2).to_string())
