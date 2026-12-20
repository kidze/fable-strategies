import sys,time; sys.path.insert(0,"C:/fable-strategies/research/timing")
from lib import *
p=load(["close","valid","liq_rank","fund_charge","qvol","tbq"])
T=pd.read_parquet("research/timing/tgt.parquet")
R=Runner(p,T)
pd.set_option("display.width",250); pd.set_option("display.max_rows",300)
for (n,w,q) in [(45,365,0.75),(30,365,0.67),(60,365,0.75)]:
    sig=sig_imb(p,n,w,q)
    print("=== imb n,w,q",n,w,q,"round trips",int((sig.loc["2021":].diff()==1).sum()),"exposure",round(sig.loc['2021':].mean(),2))
    B=battery(R,sig)
    print(B[["cagr","mdd","calmar","sharpe","exp","y21","y22","y23","y24","y25","rt"]].round(2).to_string())
