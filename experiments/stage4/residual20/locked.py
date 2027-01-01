"""Frozen replay, train only on original 134. No evaluation outcomes sent to fit."""
import json,hashlib,os,zipfile,time
from types import SimpleNamespace
import pandas as pd
import numpy as np
import network
from study import X,y,folds,rest,ix,data,S,private,std,Path
from summary import score,spearmanr,groups
cfg=pd.read_csv('V20_configs.csv').query("model=='tuned_joint'")
seeds=list(range(7,100,10))
modes=['joint','no_spectral','no_condition','no_lead','no_eeg']
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
sig=hashlib.sha256(''.join(map(sha,[__file__,'V20_configs.csv','network.py','study.py'])).encode()).hexdigest()
def design(f):
    pc,s,a=f.pc,f.spec,f.anc
    if f.mode in ('no_lead','no_eeg'):pc=0*pc
    if f.mode in ('no_spectral','no_eeg'):s=0*s
    if f.mode=='no_condition':a=0*a
    return pc,s,a,None
network.design=design
records=[]
for i,(a,b,h) in enumerate(folds,1):
    start=time.monotonic()
    dst=private/f'F20_{i}.zip'
    if not dst.exists():
        base=data['B'][i-1,ix]
        t=np.r_[a,h]
        n=len(a)
        r=y[a]-base[a]
        x=std(X[t],n)
        pc=std(x@np.linalg.svd(x[:n],full_matrices=False)[2][:32].T,n)
        spec=np.c_[std(S[t].mean(1),n),std(S[t,:,8],n)]
        f=SimpleNamespace(n=n,i=i,j=0,r=r,v=np.zeros(42),scale=max(.1,1.4826*np.median(abs(r-np.median(r)))),
            pc=pc,spec=spec,anc=std(base[t,None],n),m=np.zeros(n),mv=np.zeros(42))
        c=json.loads(cfg[cfg.dev==i].config.item())
        ep=c.pop('epoch')
        assert c['skip']==0 and not c['mini']
        out=dict(sig=sig,idx=h,config=json.dumps(c),epoch=ep,seeds=seeds,status='Completed')
        files=[]
        for mode in modes:
            f.mode=mode
            tag='F20'+sig+mode
            pred,hist=network.fit(f,[c],seeds,tag)
            out[mode]=pred[:,0,:,ep//10-1]
            out[mode+'_train']=hist[:,:,0]
            ident=hashlib.sha256(json.dumps([[c],seeds,60,tag,i,0,sha('network.py')]).encode()).hexdigest()
            files.append(private/(ident+'.pt'))
        src=dst.with_suffix('.npz')
        np.savez_compressed(src,seconds=time.monotonic()-start,**out)
        files.append(src)
        with zipfile.ZipFile(dst.with_suffix('.tmp'),'w',zipfile.ZIP_DEFLATED) as z:
            for p in files:z.write(p,p.name)
            z.writestr('sha256.json',json.dumps({p.name:sha(p) for p in files}))
        os.replace(dst.with_suffix('.tmp'),dst)
    with zipfile.ZipFile(dst) as z:
        for name,digest in json.loads(z.read('sha256.json')).items():
            assert hashlib.sha256(z.read(name)).hexdigest()==digest==sha(private/name)
    d=np.load(dst.with_suffix('.npz'))
    assert d['sig']==sig and np.array_equal(d['idx'],h)
    old=np.load(rest/f'fold{i}.npz')
    order=np.array([list(old['index']).index(ix[k]) for k in h])
    anchor=old['clinical'][order]
    assert np.allclose(anchor,data['B'][i-1,ix[h]])
    records.append((h,anchor,old['residual'][order],d))
    print(i,round(float(d['seconds']),2),flush=True)

idx,anchor,ref=[np.concatenate(x) for x in list(zip(*records))[:3]]
actual=y[idx];g=groups[idx];v=actual-anchor
assert abs(abs(v).mean()-2.40431533)<1e-6 and abs(abs(actual-ref).mean()-2.3766056)<1e-6
q=dict(clinical=np.zeros_like(v),ridge=ref-anchor)
results=[];perseed=[];byfold=[]
for mode in modes:
    preds=np.concatenate([r[-1][mode] for r in records])
    q[mode]=preds.mean(1)
    for seed,p in zip(seeds,preds.T):
        for i,j in enumerate(np.split(np.arange(210),5),1):
            perseed.append(dict(model=mode,seed=seed,fold=i,mae=abs(v[j]-p[j]).mean()))
rng=np.random.default_rng(331)
sample=np.column_stack([rng.choice(np.where(g==t)[0],(10000,sum(g==t))) for t in np.unique(g)])
for name,p in q.items():
    e=abs(v-p);pred=anchor+p
    gain=abs(actual-ref)-e
    lo,hi=np.quantile(gain[sample].mean(1),[.025,.975])
    diff=e-abs(v-q['joint'])
    l,u=np.quantile(diff[sample].mean(1),[.025,.975])
    results.append(dict(model=name,**score(v,p,g),rmse=np.mean(e**2)**.5,r2=1-np.mean(e**2)/actual.var(),
        pearson=np.corrcoef(actual,pred)[0,1],spearman=spearmanr(actual,pred).statistic,
        gain_vs_ridge=gain.mean(),lo=lo,hi=hi,dz=gain.mean()/gain.std(ddof=1) if name!='ridge' else 0,
        improved=int(sum(abs(v)-e>1e-8)),better_than_ridge=int(sum(gain>1e-8)),
        excess_vs_joint=diff.mean(),lower=l,upper=u))
    for i,j in enumerate(np.split(np.arange(210),5),1):
        byfold.append(dict(model=name,fold=i,mae=e[j].mean(),gain_vs_ridge=gain[j].mean()))
for k,arr in [('metrics',results),('folds',byfold),('seed',perseed)]:
    pd.DataFrame(arr).to_csv('F20_'+k+'.csv',index=False,float_format='%.8g')
