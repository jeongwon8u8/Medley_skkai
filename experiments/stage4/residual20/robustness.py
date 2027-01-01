"""Seed stability and paired diagnostic checks. Original training/validation folds only."""
from dscore import load,metrics
import numpy as np,pandas as pd
out=[]
for i in range(1,6):
    run,r,g,models=load('G20',i)
    _,v,gg,earlier=load('E20',i)
    assert np.array_equal(r,v) and np.array_equal(g,gg)
    chosen=pd.read_csv('E20_selected.csv').query("model=='expert' and dev==@i").iloc[0].trial
    assert np.array_equal(models['locked'][:5],earlier[chosen])
    for name in ['locked','R56','tuned_joint']:
        vals=models[name]
        q,p=vals.mean(0).T
        scores=[metrics(r,*a.T) for a in vals]
        for group,idx in [('all',np.ones(len(r),bool)),('pd_eeg',g=='pd_eeg'),('iowa',g=='iowa')]:
            def score(key):
                w=vals[:,idx,0]
                if key=='mae':return abs(w-r[idx]).mean(1)
                return (w*r[idx]>0).mean(1)
            out.append(dict(dev=i,model=name,cohort=group,mae_sd=score('mae').std(),
                direction_sd=score('direction').std(),mean_prediction_sd=vals[:,idx,0].std(0).mean(),
                unanimous=((vals[:,idx,0]>0).mean(0)%1==0).mean(),**metrics(r[idx],q[idx],p[idx])))
df=pd.DataFrame(out)
df.to_csv('G20_stability.csv',index=False,float_format='%.7g')
print(df.groupby(['model','cohort'])[['mae','direction','balanced','mae_sd','direction_sd','unanimous']].mean().round(4).to_string())
for ref in ['R56','tuned_joint']:
    a=pd.read_csv('G20_paired.csv').query("model=='locked' and ref==@ref")
    print(ref,int(a.fold_wins.sum()),sum(a.mae_lo>0),sum(a.dir_lo>0))
for tag in ['D20','T20','E20','G20']:
    import json,zipfile
    from study import private
    print(tag,sum(json.loads(zipfile.ZipFile(private/f'{tag}_{i}.zip').read('run.json'))['seconds'] for i in range(1,6)))
