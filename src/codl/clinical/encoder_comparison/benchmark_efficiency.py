import os,sys,json,time,statistics,math
from pathlib import Path
from zipfile import ZipFile
import pandas as pd,numpy as np,torch
from torch import nn
from sklearn.linear_model import Ridge
from tabm import TabM
from tabicl import TabICLRegressor
root, ft_checkout, checkpoint, output = map(Path, sys.argv[1:])
sys.path.insert(0,str(Path(__file__).resolve().parent/'supplement/code'))
from extend import generate,validate,add_raw,C0,C1,MOTOR,UID
from encoders import ClinicalEncoder,TeamFT
torch.set_num_threads(1)
torch.manual_seed(7)
old=pd.read_csv(root/'orig/oof_predictions.csv')
base=old.query("experiment=='C0_all' and model=='mean' and seed==7").set_index(UID)
data=base[['cohort','moca']].rename(columns={'moca':'moca_total'}).copy()
for c,name,age,sex in [('pd_eeg','pd','age','sex'),('iowa','iowa','AGE','GENDER')]:
    p=root/f'source/{name}.tsv'
    raw=pd.read_csv(p,sep='\t',encoding='utf-8-sig').set_index('participant_id')
    raw.index=c+'__'+raw.index
    ids=data.index[data.cohort==c]
    data.loc[ids,'age']=raw.loc[ids,age]
    data.loc[ids,'sex']=raw.loc[ids,sex].map({'F':0.,'M':1.})
    add_raw(data,p,c)
folds=generate(data.to_dict('index'),json.loads((Path(__file__).resolve().parent/'supplement/code/split_config.json').read_text()))
validate(folds,data.to_dict('index'))
mae=pd.read_csv(root/'orig/mae_summary.csv').set_index(['experiment','model'])['mean'].to_dict()
mae.update(pd.read_csv(root/'supplement/results/summary.csv').set_index(['experiment','model']).OOF_MAE.to_dict())
with ZipFile(root/'source/moca_followup_5fold.zip') as z:
    mae.update(pd.read_csv(z.open('results/summary.csv'),index_col=0).stack().to_dict())
records=[]
def measure(fn,n):
    fn();fn()
    times=[]
    for _ in range(7 if n>1 else 5):
        t=time.perf_counter_ns()
        for _ in range(n):fn()
        times.append((time.perf_counter_ns()-t)/n/1e6)
    return statistics.median(times)
for exp,cols,c in [('C0_all',C0,None),('iowa_motor_matched_C0',C0,'iowa'),('iowa_motor',MOTOR,'iowa'),('pd_eeg_motor_matched_C0',C0,'pd_eeg'),('pd_eeg_motor',MOTOR,'pd_eeg'),('pd_C1',C1,'pd_eeg')]:
    eligible=data if c is None else data[data.cohort==c].dropna(subset=C1 if c=='pd_eeg' else MOTOR)
    for f in folds:
        k=f['fold_id']
        assert set(f['test'])==set(base.index[base.fold==k])
        tr,te=[eligible.loc[[u for u in f[g] if u in eligible.index]] for g in ['train','test']]
        X=tr[cols].to_numpy(dtype=np.float32)
        T=te[cols].to_numpy(dtype=np.float32)
        y=tr.moca_total.to_numpy(dtype=np.float32)
        mu=X.mean(0);sd=X.std(0);sd[sd==0]=1;mu[1]=0;sd[1]=1
        x=torch.tensor((X-mu)/sd)
        test=torch.tensor((T-mu)/sd)
        for (e,m),score in mae.items():
            if e!=exp or (k!=1 and m not in ('spline','gate','interaction')):continue
            local=None
            if m=='TabICLv2':
                model=TabICLRegressor(model_path=str(checkpoint),device='cpu',n_estimators=8,n_jobs=1,random_state=7).fit(X,y)
                count=sum(p.numel() for p in model.model_.parameters());local=0
                fn=lambda b:model.predict(T[:b])
            elif m in ('mean','ridge','linear_correction','residual_encoder'):
                nr=len(cols) if m=='ridge' else 3
                r=Ridge().fit(x[:,:nr],y); corr=Ridge().fit(x[:,3:],y) if m=='linear_correction' else None
                net=nn.Sequential(nn.Linear(2,4),nn.GELU(),nn.Linear(4,1)).eval()
                def fn(b):
                    if m=='mean':return np.full(b,ybar)
                    pred=r.predict(test[:b,:nr].numpy())
                    if m=='residual_encoder':pred=pred+net(test[:b,3:]).flatten().numpy()
                    if m=='linear_correction':pred=pred+corr.predict(test[:b,3:].numpy())
                    return pred
                ybar=float(y.mean())
                count={'mean':1,'ridge':nr+1,'linear_correction':7,'residual_encoder':21}[m]
            else:
                if m=='team_ft': net=TeamFT(x,ft_checkout)
                elif m=='MLP_ensemble':net=nn.ModuleList([ClinicalEncoder('mlp',x) for _ in range(3)])
                elif m=='TabM':net=TabM.make(n_num_features=len(cols),d_out=1,k=4,d_block=16,n_blocks=1,dropout=0.)
                else:net=ClinicalEncoder(m,x)
                net.eval()
                def fn(b):
                    z=test[:b]
                    if m=='MLP_ensemble':return torch.stack([member(z) for member in net]).mean(0)
                    if m=='TabM':return net(z).mean(1)
                    return net(z)
                count=sum(p.numel() for p in net.parameters())
            with torch.inference_mode():
                times=[measure(lambda:fn(b),1 if m=='TabICLv2' else 100) for b in (1,16)] if k==1 else [None,None]
            records.append(dict(experiment=e,model=m,fold=k,parameters=count,local_fitted=count if local is None else local,OOF_MAE=score,b1_ms=times[0],b16_ms=times[1]))
    print(exp,flush=True)
pd.DataFrame(records).to_csv(output,index=False)
