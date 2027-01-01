"""Pair within identical internal splits and expert heads, before selection."""
import pandas as pd
import numpy as np
trial=pd.read_csv('focus_trials.csv')
t=trial[trial['head'].isin(['oneMagnitude','locked'])].copy()
assert t.groupby(['ch','head']).dev.nunique().eq(5).all()
t=t[(t.loss=='base')|(t.adjust=='base')].copy()
assert t.groupby(['ch','head','dev']).size().eq(16).all()
t['factor']=np.where(t.loss=='base',t.adjust,t.loss)
measures=['mae','rmse','direction','balanced','up','down','improved','size','wrong','over','brier','ece','sd','J']
base=t[t.factor=='base'].set_index(['ch','head','dev'])[measures]
for m in measures:
    t['delta_'+m]=t[m]-t.set_index(['ch','head','dev']).index.map(base[m])
a=t.groupby(['ch','head','factor'])[[*measures,*['delta_'+m for m in measures]]].mean()
a.to_csv('focus_factors.csv',float_format='%.7g')
for ch in [7,20]:
    print(a.loc[ch].sort_values('J')[['mae','direction','balanced','down','wrong','J']].head(6).round(4).to_string())
