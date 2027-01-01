"""No original test targets in training inputs. Pooled summaries are exploratory."""
import sys,json,os,hashlib,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np,pandas as pd
from types import SimpleNamespace
from study import load,S,cache,P,groups,ids,y,folds,archive,rows,std
def features(ch):
    x,u,yy,_=load(ch)
    assert u==ids and np.array_equal(y,yy)
    return x,S if ch==20 else S[:,[14,17,18,19,16,13,5]]
from scipy.special import expit
import torch as T
import torch.nn.functional as F
T.set_num_threads(1)
root=P/'distribution_v3';root.mkdir(exist_ok=True)
raw={r['subject_uid']:r for r in rows(archive.read('reproduction/kit/clinical_raw_210.csv'))}
C=np.array([[float(raw[k][s] or 'nan') for s in ['age','sex','motor','motor_missing']] for k in ids])
def clinical(a,u,drop=False,transfer=False):
    c=C.copy()
    for mask in [np.ones(len(y),bool)] if transfer else [groups==t for t in np.unique(groups)]:
        v=c[a[mask[a]],2]
        c[mask,2]=np.nan_to_num((c[mask,2]-np.nanmean(v))/np.nanstd(v))
    c=std(c[u],len(a))
    if drop:c[:,2:]=0
    return c
def build(x,s,a,b,anchor,i,j,drop=False,transfer=False):
    n=len(a);u=np.r_[a,b]
    assert len(set(u))==len(u)
    xx=std(x[u],n)
    _,sv,v=np.linalg.svd(xx[:n],full_matrices=False)
    rank=int(sum(sv>sv[0]*1e-10))
    pc=std(xx@v[:rank].T,n)
    z=std(s[u].mean(1),n)
    anc=std(anchor[:,None],n)
    return SimpleNamespace(a=a,b=b,n=n,i=i,j=j,u=u,x=xx,pc=pc,z=z,c=clinical(a,u,drop,transfer),anc=anc,
        anchor=anchor,r=y[a]-anchor[:n],cohort=(groups[u]=='iowa').astype(int),aux=z[:,[8,6]])
def inner(x,s,i,j):
    w=cache('inner01',i,j)
    a,b=w['a'],w['idx']
    assert not set(np.r_[a,b])&set(folds[i-1][2])
    return build(x,s,a,b,np.r_[y[a]-w['r'],y[b]-w['v']],i,j)
def ref(ch,i):
    d=np.load(P/'focus_v3'/f'inner{ch:02d}_{i}'/'predictions.npz')
    lock=pd.read_csv('../focus_lock.csv')
    k=lock.query('ch==@ch and dev==@i').iloc[0].expert
    return d,{name:d[key][...,0] for name,key in [('Expert',k),('Ridge','ridge_base_base'),('Joint','joint_base_base')]}
def metrics(r,q,g,yy):
    err=abs(r-q);hit=r*q>0;gain=abs(r)-err
    def rate(mask):return float(hit[mask].mean()) if mask.any() else np.nan
    up=rate(r>0);down=rate(r<0)
    return dict(mae=err.mean(),rmse=np.mean(err**2)**.5,r2=1-np.mean(err**2)/np.var(yy),
        direction=hit.mean(),balanced=(up+down)/2,up=up,down=down,
        small=rate(abs(r)<1),medium=rate((abs(r)>=1)&(abs(r)<3)),large=rate(abs(r)>=3),
        coverage=(abs(q)>1e-8).mean(),improved=(gain>1e-8).mean(),size=abs(q).mean(),
        wrong=abs(q[r*q<0]).sum()/len(r),over=np.maximum(0,np.sign(r)*q-2*abs(r)).mean(),
        pd=err[g=='pd_eeg'].mean() if (g=='pd_eeg').any() else np.nan,iowa=err[g=='iowa'].mean() if (g=='iowa').any() else np.nan)
def effect(r,q,ref,ix):
    gain=abs(r-ref)-abs(r-q)
    lo,hi=np.quantile(gain[ix].mean(1),[.025,.975])
    return dict(gain=gain.mean(),dz=gain.mean()/gain.std(ddof=1) if gain.std()>0 else 0,lo=lo,hi=hi)
def boot(g):
    rng=np.random.default_rng(234)
    return np.column_stack([rng.choice(np.where(g==t)[0],(5000,sum(g==t))) for t in np.unique(g)])
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def digest(*args):return hashlib.sha256(json.dumps(args,sort_keys=True).encode()).hexdigest()
def commit(folder,pred,meta):
    assert all(np.isfinite(v).all() for v in pred.values())
    np.savez_compressed(folder/'pending.npz',**pred)
    os.replace(folder/'pending.npz',folder/'data.npz')
    hashes={p.name:sha(p) for p in folder.iterdir() if p.suffix in ['.pt','.npz']}
    (folder/'pending.json').write_text(json.dumps(dict(meta,hashes=hashes,status='Completed'),default=lambda a:a.item()))
    os.replace(folder/'pending.json',folder/'run.json')
def read(folder):
    info=json.loads((folder/'run.json').read_text())
    for name,v in info['hashes'].items():assert sha(folder/name)==v
    return info,np.load(folder/'data.npz')
def family(key):return key.split('@')[0]
def execute(stage,fn,settings,ch=20,dependencies=()):
    x,s=features(ch)
    sig=digest(stage,ch,settings,[sha(k) for k in ['common.py',*dependencies]])
    rec=[];individual=[];profiles=[]
    for i in range(1,6):
        path=root/f'{stage}_{i}';path.mkdir(exist_ok=True)
        if not (path/'run.json').exists():
            start=time.monotonic();pred={};confs=[]
            for j in range(4):
                f=inner(x,s,i,j)
                values,config=fn(f,path,settings)
                for k,v in values.items():
                    assert v.shape[-1]==len(f.b),k
                    pred[f'{j}_{k}']=v
                pred[f'{j}_idx']=f.b
                confs.append(config)
            commit(path,pred,dict(sig=sig,settings=settings,configs=confs,seconds=time.monotonic()-start))
        run,d=read(path);assert run['sig']==sig
        reference,arr=ref(ch,i)
        idx=np.concatenate([d[f'{j}_idx'] for j in range(4)])
        assert np.array_equal(idx,reference['idx'])
        v=reference['v'];g=groups[idx];iy=y[idx];ix=boot(g)
        for k in d.files:
            if k.startswith('0_') and k!='0_idx' and not k.startswith('0_aux_'):
                arr[k[2:]]=np.concatenate([d[str(j)+k[1:]] for j in range(4)],axis=1)
        for j,config in enumerate(run['configs']):
            for k,val in config.items():profiles.append(dict(dev=i,inner=j,key=k,config=json.dumps(val,sort_keys=True)))
        baseline=arr['Expert'].mean(0)
        for key,a in arr.items():
            q=a.mean(0)
            err=abs(a-v)
            row=dict(dev=i,family=family(key),key=key,seeds=len(a),seed_sd=err.mean(1).std(),
                fold_sd=abs(v-q).reshape(4,-1).mean(1).std(),**metrics(v,q,g,iy))
            rec.append(row)
            for j in range(4):
                sl=slice(42*j,42*(j+1))
                for k,vals in enumerate(a):
                    individual.append(dict(dev=i,inner=j,key=key,seed=7+10*k if len(a)>1 else -1,
                        mae=err[k,sl].mean(),direction=(vals[sl]*v[sl]>0).mean()))
        for key in pd.DataFrame(rec).query('dev==@i').groupby('family').mae.idxmin():
            rec[key].update(effect(v,arr[rec[key]['key']].mean(0),baseline,ix))
        print(stage,i,round(run['seconds'],2),flush=True)
    df=pd.DataFrame(rec)
    best=df.loc[df.groupby(['dev','family']).mae.idxmin()]
    summary=best.groupby('family').mean(numeric_only=True).drop(columns='dev').sort_values('mae')
    summary['wins']=best.assign(win=best.gain>1e-8).groupby('family').win.sum()
    for key,arr in [('profiles',profiles),('trials',df),('seeds',individual),('selected',best),('summary',summary.reset_index())]:
        pd.DataFrame(arr).to_csv(stage+'_'+key+'.csv',index=False,float_format='%.8g')
    print(summary[['mae','direction','balanced','large','wrong','pd','iowa','wins']].round(4).to_string())
