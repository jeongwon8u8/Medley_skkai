"""Summarize the completed run; argv: previous OOF, new OOF directory, export directory."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
prev, chunks, dest=map(Path,sys.argv[1:])
dest.mkdir(exist_ok=True)
old=pd.read_csv(prev)
new=pd.concat([pd.read_csv(p) for p in sorted(chunks.glob('*.csv'))],ignore_index=True)
keys=['experiment','subject_uid','fold','seed']
base=old[old.model=='ridge'].set_index(keys).sort_index()
for name in ['TabM','TabICLv2','residual_encoder','linear_correction','motor_ridge_check']:
    ref=base if name in ('TabM','TabICLv2') else base[base.index.get_level_values('experiment')=='pd_C1']
    actual=new[new.model==name].set_index(keys).sort_index()
    assert ref.index.equals(actual.index) and np.array_equal(ref.moca,actual.moca) and np.isfinite(actual.prediction).all(),name
def paired_pred(model,exp,table):
    return table[(table.model==model)&(table.experiment==exp)].set_index(['subject_uid','fold','seed']).prediction.sort_index()
a=paired_pred('motor_ridge_check','pd_C1',new)
b=paired_pred('ridge','pd_eeg_motor',old)
assert a.index.equals(b.index) and np.allclose(a,b,atol=5e-6)
idx=['experiment','subject_uid','fold','moca']
ensemble=old[old.model=='mlp'].groupby(idx,as_index=False).prediction.mean().assign(seed=-1,model='MLP_ensemble')
d=pd.concat([new[new.model!='motor_ridge_check'],old[old.model.isin(['ridge','team_ft'])],ensemble],ignore_index=True)
d=d.drop(columns=['cohort','absolute_error'],errors='ignore')
d['error']=(d.prediction-d.moca).abs()
d.to_csv(dest/'oof.csv',index=False)
seed=d.groupby(['experiment','model','seed']).error.mean()
seed.to_csv(dest/'seed_mae.csv')
d.groupby(['experiment','model','seed','fold']).error.mean().to_csv(dest/'fold_mae.csv')
summary=seed.groupby(level=[0,1]).mean().unstack()
summary.to_csv(dest/'summary.csv')
print(summary.round(4).to_string())
e=d.groupby(['experiment','model','subject_uid']).error.mean()
def diff(exp1,m1,exp2,m2):
    left=e[exp1,m1].sort_index()
    right=e[exp2,m2].sort_index()
    assert left.index.equals(right.index)
    delta=(left-right).to_numpy()
    boot=np.random.default_rng(42).choice(delta,(10000,len(delta))).mean(axis=1)
    return [exp1,m1,exp2,m2,len(delta),delta.mean(),*np.quantile(boot,[.025,.975])]
out=[]
for name in ['ridge','team_ft','MLP_ensemble','TabM','TabICLv2']:
    out.append(diff('pd_eeg_motor',name,'pd_C1',name))
for name in ['linear_correction','residual_encoder']:
    out.append(diff('pd_eeg_motor','ridge','pd_C1',name))
res=pd.DataFrame(out,columns=['before','model_before','after','model_after','n','gain','lo95','hi95'])
res.to_csv(dest/'duration_ledd_gains.csv',index=False)
print(res.round(4).to_string(index=False))
