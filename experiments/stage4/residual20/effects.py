"""Descriptive decomposition, no model fitting or selection."""
from study import private,y,rest,ix
import numpy as np
import pandas as pd
rows=[]
for i in range(1,6):
    d=np.load(private/f'F20_{i}.npz')
    old=np.load(rest/f'fold{i}.npz')
    order=[list(old['index']).index(ix[k]) for k in d['idx']]
    anchor=old['clinical'][order]
    v=y[d['idx']]-anchor
    for name,p in [('ridge',old['residual'][order]-anchor),('joint',d['joint'].mean(1))]:
        gain=abs(v)-abs(v-p)
        rows.append(dict(model=name,benefit=np.maximum(gain,0).mean(),
            wrong_loss=-gain[v*p<0].sum()/42,overshoot_loss=-gain[(v*p>0)&(gain<0)].sum()/42,
            harm=np.maximum(-gain,0).mean()))
df=pd.DataFrame(rows).groupby('model').mean()
print(df)
df.to_csv('F20_effects.csv',float_format='%.8g')
for stage in ['L20','N20','H20','V20','F20']:
    print(stage,sum(float(np.load(private/f'{stage}_{i}.npz')['seconds']) for i in range(1,6)))
print(pd.read_csv('F20_seed.csv').groupby(['model','seed']).mae.mean().groupby(level=0).agg(['min','std','max']))
