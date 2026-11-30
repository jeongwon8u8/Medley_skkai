"""Arguments: previous ridge OOF CSV and network results directory."""
from pathlib import Path
import sys
import pandas as pd
import numpy as np
rid,path=map(Path,sys.argv[1:])
r=pd.read_csv(rid).assign(model='ridge',seed=0)
d=pd.concat([r,*[pd.read_csv(path/f'net_{s}.csv') for s in (7,17,27)]],ignore_index=True)
assert len(d)==208*7 and not d.duplicated(['model','seed','subject_uid']).any()
assert np.isfinite(d[['baseline','with_motor']]).all().all()
for name in ['baseline','with_motor']:
    d['ae_'+name]=(d[name]-d.moca_total).abs()
d['gain']=d.ae_baseline-d.ae_with_motor
d.to_csv(path/'oof.csv',index=False)
t=pd.concat([d,d.assign(cohort='전체')])
for cols,name in [(['model','cohort','seed'],'seed'),(['model','cohort','seed','fold'],'seed_fold')]:
    t.groupby(cols)[['ae_baseline','ae_with_motor','gain']].mean().to_csv(path/f'{name}_summary.csv')
s=[]
for m,g in d.groupby('model'):
    patients=g.groupby(['subject_uid','cohort'],as_index=False)[['ae_baseline','ae_with_motor','gain']].mean()
    rng=np.random.default_rng(42)
    for c,h in [('전체',patients),*patients.groupby('cohort')]:
        samples=np.zeros(10000)
        for _,j in h.groupby('cohort'):
            samples+=rng.choice(j.gain.to_numpy(),(10000,len(j)),replace=True).sum(1)
        interval=np.quantile(samples/len(h),[.025,.975])
        s.append([m,c,len(h),h.ae_baseline.mean(),h.ae_with_motor.mean(),h.gain.mean(),*interval])
out=pd.DataFrame(s,columns=['model','cohort','n','baseline_mae','motor_mae','gain','lo95','hi95'])
print(out.round(5).to_string(index=False))
out.to_csv(path/'summary.csv',index=False)
