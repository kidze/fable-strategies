import sys; sys.path.insert(0,"C:/fable-strategies/research/timing")
from lib import *
import time
t=time.time()
p = load()
A = build(p)
T, m = targets(p)
A.to_parquet("C:/fable-strategies/research/timing/agg.parquet"); T.to_parquet("C:/fable-strategies/research/timing/tgt.parquet")
print(time.time()-t, A.shape)
pd.set_option("display.width",250); pd.set_option("display.max_rows",100)
s=A.loc["2021-01-01":]
print(pd.DataFrame({"first":A.apply(lambda x:x.first_valid_index()),"n2021":s.loc[:"2021-12-31"].notna().mean(),"n2022":s.loc["2022":].notna().mean(),"mean":s.mean(),"std":s.std()}))
