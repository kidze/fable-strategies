import sys; sys.path.insert(0,'.')
import fable, numpy as np, pandas as pd
from fable.data import load_d1x
from fable.xs import universe
p=load_d1x(dev=True)
print(p.index[0],p.index[-1],len(p.coins))
u100=universe(p,100,30); u50=universe(p,50,30)
sp=p.sp_close.notna()
print((p.sp_qvol>0).sum().sum())
for y in range(2020,2026):
    m=p.index.year==y
    print(y,'top100 n',u100[m].sum(1).mean().round(1),'with spot',(u100&sp)[m].sum(1).mean().round(1),
          'top50',u50[m].sum(1).mean().round(1),'with spot',(u50&sp)[m].sum(1).mean().round(1))
# spot share of volume
sh=(p.sp_qvol/(p.sp_qvol+p.qvol))
print(sh.where(u100&sp).stack().describe())
# price gap
gap=(p.close/p.sp_close-1).where(u100&sp)
print(gap.stack().describe())
print(p.prem_avg.where(u100).stack().describe())
# check spot after valid: sp_close flat-filled?
x=p.sp_close.where(u100).stack()
print(p.sp_qvol.where(u100&sp).stack().describe())
print(((p.sp_qvol==0)&sp&u100).sum().sum(), (sp&u100).sum().sum())
print(p.sp_tbq.where(u100&sp).stack().describe())
