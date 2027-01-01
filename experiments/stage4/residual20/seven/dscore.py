"""Aggregate all inner predictions, preserving trial/seed and cohort contrasts."""
from summary import read
from study import private
import pandas as pd, numpy as np,sys,json,zipfile,hashlib
from scipy.special import expit
def metrics(r,q,p):
    e=abs(r-q);gain=abs(r)-e
    on=abs(q)>1e-8
    hit=(r*q>0)&on
    up=hit[r>0].mean();down=hit[r<0].mean()
    bins=np.minimum((p*10).astype(int),9)
    ece=sum(abs((p-(r>0))[bins==k].sum()) for k in range(10))/len(r)
    return dict(mae=e.mean(),rmse=np.mean(e**2)**.5,direction=hit.mean(),balanced=(up+down)/2,
        up=up,down=down,coverage=on.mean(),active=hit.sum()/on.sum() if on.any() else np.nan,
        improved=(gain>1e-8).mean(),size=abs(q).mean(),benefit=np.maximum(gain,0).mean(),
        wrong=(-gain[r*q<0]).sum()/len(r),over=(-gain[(r*q>0)&(gain<0)]).sum()/len(r),
        brier=np.mean((p-(r>0))**2),ece=ece,objective=e.mean()-.5*(hit.mean()+(up+down)/2))
def family(k):
    if k=='tuned_joint':return k
    name=k.split('@')[0].split('_')[0]
    return {'sign':'D1'}.get(name,name)
def load(tag,i,verify=False):
    file=private/f'{tag}_{i}.zip'
    if verify:assert (private/'restored01'/file.name).read_bytes()==file.read_bytes()
    with zipfile.ZipFile(file) as z:
        run=json.loads(z.read('run.json'))
        for name,h in run['sha'].items():assert hashlib.sha256(z.read(name)).hexdigest()==h
    d=np.load(file.with_suffix('.npz'))
    assert hashlib.sha256(file.with_suffix('.npz').read_bytes()).hexdigest()==run['sha'][file.with_suffix('.npz').name]
    _,v,b,g,p,_=read('L07',i)
    assert np.array_equal(b,np.concatenate([d[f'{j}_idx'] for j in range(4)]))
    preds={key[2:]:np.concatenate([d[str(j)+key[1:]] for j in range(4)],1) for key in d.files if key.startswith('0_') and key!='0_idx'}
    for source,model in [('L07','R56'),('V07','tuned_joint')]:
        _,vv,bb,_,pp,_=read(source,i)
        assert np.array_equal(b,bb) and np.array_equal(v,vv)
        arr=pp[model]
        q=arr[:,abs(v[:,None]-arr).mean(0).argmin()][None] if arr.ndim==2 else arr[:,0].T
        preds[model]=np.stack([q,expit(q)],-1)
    return run,v,g,preds
def report(tag,verify):
    rows=[];seedrows=[];secs=[]
    for i in range(1,6):
        run,v,g,preds=load(tag,i,verify)
        secs.append(run['seconds'])
        for k,vals in preds.items():
            base=dict(dev=i,model=family(k),trial=k)
            for j,(q,p) in enumerate(vals.transpose(0,2,1)):
                seedrows.append(dict(**base,seed=7+10*j if len(vals)>1 else -1,**metrics(v,q,p)))
            q,p=vals.mean(0).T
            for group in ['all','pd_eeg','iowa']:
                idx=g==group if group!='all' else np.ones(len(v),bool)
                rows.append(dict(**base,cohort=group,**metrics(v[idx],q[idx],p[idx])))
    df=pd.DataFrame(rows);allrows=df[df.cohort=='all']
    best=allrows.loc[allrows.groupby(['dev','model']).objective.idxmin()].copy()
    for model in ['R56','tuned_joint']:
        ref=best[best.model==model].set_index('dev')
        best['beats_'+model]=(best.mae<best.dev.map(ref.mae))&(best.direction>best.dev.map(ref.direction))
    summary=best.groupby('model').mean(numeric_only=True).drop(columns='dev').sort_values('objective')
    print(sum(secs),summary[['mae','direction','balanced','coverage','beats_R56','beats_tuned_joint']].round(4).to_string())
    for key,table in [('trials',df),('seed',pd.DataFrame(seedrows)),('selected',best),('summary',summary.reset_index())]:
        table.to_csv(tag+'_'+key+'.csv',float_format='%.7g',index=False)
if __name__=='__main__':report(sys.argv[2],'--verify' in sys.argv)


