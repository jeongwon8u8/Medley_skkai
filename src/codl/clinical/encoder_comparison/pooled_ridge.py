"""Usage: python pooled.py Clinical_Dataset.zip pd.tsv iowa.tsv output_dir"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from run import load_package, add_raw, UID
pkg,pd_path,ia_path,out=map(Path,sys.argv[1:])
out.mkdir(exist_ok=True,parents=True)
d,s=load_package(pkg)
add_raw(d,pd_path,'pd_eeg')
add_raw(d,ia_path,'iowa')
d=d.dropna(subset=['motor'])
assert d.cohort.value_counts().to_dict()=={'pd_eeg':108,'iowa':100}
results=[]; settings=[]
for fold,rows in s[s[UID].isin(d.index)].groupby('fold_id'):
    tr,va,te=[d.loc[rows.loc[rows.split==k,UID]] for k in ('train','val','test')]
    x=pd.DataFrame(index=d.index)
    x['age']=(d.age-tr.age.mean())/tr.age.std(ddof=0)
    x['sex']=d.sex
    x['cohort']=(d.cohort=='iowa').astype(float)
    for c in ['pd_eeg','iowa']:
        values=tr.loc[tr.cohort==c,'motor']
        x[c+'_motor']=((d.motor-values.mean())/values.std(ddof=0)).where(d.cohort==c,0.)
    result=te[['cohort','moca_total']].copy().assign(fold=fold)
    for model,cols in [('baseline',['age','sex','cohort']),('with_motor',list(x.columns))]:
        fits=[Ridge(alpha=a).fit(x.loc[tr.index,cols],tr.moca_total) for a in (.1,1.,10.,100.)]
        best=min(fits,key=lambda f:np.mean(np.abs(f.predict(x.loc[va.index,cols])-va.moca_total)))
        result[model]=best.predict(x.loc[te.index,cols])
        settings.append(dict(fold=fold,model=model,alpha=best.alpha,train=len(tr),val=len(va),test=len(te)))
    results.append(result)
r=pd.concat(results,verify_integrity=True)
assert set(r.index)==set(d.index) and np.isfinite(r[['baseline','with_motor']]).all().all()
for model in ('baseline','with_motor'):
    r['ae_'+model]=(r[model]-r.moca_total).abs()
r['gain']=r.ae_baseline-r.ae_with_motor
summary=[]
rng=np.random.default_rng(42)
for label,g in [('전체',r),*r.groupby('cohort')]:
    samples=0.
    for _,grp in g.groupby('cohort'):
        samples+=rng.choice(grp.gain.to_numpy(),(10000,len(grp)),replace=True).sum(1)
    ci=np.quantile(samples/len(g),[.025,.975])
    summary.append([label,len(g),g.ae_baseline.mean(),g.ae_with_motor.mean(),g.gain.mean(),*ci])
summary=pd.DataFrame(summary,columns=['cohort','n','baseline_MAE','motor_MAE','gain','lo95','hi95'])
print(summary.to_string(index=False))
print(r.groupby(['fold','cohort']).gain.mean())
summary.to_csv(out/'summary.csv',index=False)
r.to_csv(out/'oof_predictions.csv')
pd.DataFrame(settings).to_csv(out/'settings_by_fold.csv',index=False)
pd.concat([r,r.assign(cohort='전체')]).groupby(['fold','cohort']).agg(n=('gain','size'),baseline_MAE=('ae_baseline','mean'),motor_MAE=('ae_with_motor','mean'),gain=('gain','mean')).to_csv(out/'fold_mae.csv')
