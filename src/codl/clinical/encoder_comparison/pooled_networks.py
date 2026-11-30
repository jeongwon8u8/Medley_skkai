"""Arguments: package.zip PD.tsv Iowa.tsv previous_ridge_oof.csv FT_checkout outdir seed"""
import sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
import torch
from run import load_package, add_raw, predict, UID
pkg,pdpath,iwpath,reference,repo,out=map(Path,sys.argv[1:7])
seed=int(sys.argv[7])
torch.set_num_threads(1)
d,s=load_package(pkg)
for c,p in [('pd_eeg',pdpath),('iowa',iwpath)]:
    add_raw(d,p,c)
d=d.dropna(subset=['motor'])
prior=pd.read_csv(reference).set_index(UID,verify_integrity=True)
assert set(d.index)==set(prior.index) and d.cohort.value_counts().to_dict()=={'pd_eeg':108,'iowa':100}
records=[]
for fold,rows in s[s[UID].isin(d.index)].groupby('fold_id'):
    groups=[d.loc[rows.loc[rows.split==k,UID]] for k in ('train','val','test')]
    tr,va,te=groups
    assert set(te.index)==set(prior.index[prior.fold==fold])
    assert np.array_equal(te.moca_total,prior.loc[te.index,'moca_total'])
    x=pd.DataFrame(index=d.index)
    x['age']=(d.age-tr.age.mean())/tr.age.std(ddof=0)
    x['sex']=d.sex
    x['cohort']=(d.cohort=='iowa').astype(float)
    for c in ('pd_eeg','iowa'):
        values=tr.loc[tr.cohort==c,'motor']
        x[c+'_motor']=((d.motor-values.mean())/values.std(ddof=0)).where(d.cohort==c,0.)
    for name in ['team_ft','mlp']:
        r=te[['cohort','moca_total']].copy().assign(model=name,fold=fold,seed=seed)
        for label,cols in [('baseline',['age','sex','cohort']),('with_motor',list(x))]:
            args=SimpleNamespace(team_repo=repo,epochs=200,categorical_indices=(1,2))
            X=[torch.tensor(x.loc[g.index,cols].to_numpy(),dtype=torch.float32) for g in groups]
            y=[torch.tensor(g.moca_total.to_numpy(),dtype=torch.float32) for g in (tr,va)]
            r[label]=predict(name,X,y,seed,args)
        records.append(r)
out.mkdir(exist_ok=True,parents=True)
pd.concat(records).to_csv(out/f'net_{seed}.csv')
