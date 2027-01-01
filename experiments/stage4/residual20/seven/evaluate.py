"""Descriptive paired comparisons within each development set only."""
import numpy as np
import pandas as pd
from summary import read,score,spearmanr
from study import y
rows=[]
for i in range(1,6):
    d,v,b,g,p,z=read('L07',i)
    ref=p['R56']
    ref=ref[:,abs(v[:,None]-ref).mean(0).argmin()]
    dv,vv,bb,gg,pp,_=read('V07',i)
    assert np.array_equal(bb,b) and np.array_equal(vv,v)
    rng=np.random.default_rng(178+i)
    indices=np.column_stack([rng.choice(np.where(g==t)[0],(10000,sum(g==t))) for t in np.unique(g)])
    for model,q in dict(anchor=np.zeros_like(v),R56=ref,**{k:a[:,0].mean(1) for k,a in pp.items()}).items():
        actual=y[b].reshape(-1)
        est=actual-v+q
        gain=abs(v-ref)-abs(v-q)
        lo,hi=np.quantile(gain[indices].mean(1),[.025,.975])
        rows.append(dict(dev=i,model=model,**score(v,q,g),rmse=np.mean((v-q)**2)**.5,
            r2=1-np.mean((v-q)**2)/actual.var(),pearson=np.corrcoef(actual,est)[0,1],
            spearman=spearmanr(actual,est).statistic,paired_gain=gain.mean(),lo=lo,hi=hi,
            dz=gain.mean()/gain.std(ddof=1) if gain.std() else 0,
            wrong_loss=np.maximum(0,abs(v-q)-abs(v))[q*v<0].sum()/len(v),
            excess_loss=np.maximum(0,abs(v-q)-abs(v))[q*v>0].sum()/len(v)))
df=pd.DataFrame(rows)
df.to_csv('V07_paired.csv',index=False,float_format='%.7g')
print(df.groupby('model')[['rmse','r2','pearson','spearman','dz','wrong_loss','excess_loss']].mean().round(4).to_string())
print(df.groupby('model').apply(lambda d:sum(d.lo>0)))
