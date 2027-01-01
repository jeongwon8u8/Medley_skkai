"""Trusted local only. Use recovered EEG predictions, never rescore completed workers."""
import io
import itertools
import json
import math
import re
import tarfile
import zipfile
import hashlib
import torch
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from baseline import P, grid, load, rows, sha
from report import compare, save, paired, boot, parts, groups, y, idx, cat, order, ref, root

torch.set_num_threads(1)
q=P/'local_clinical'
def restore():
    q.mkdir(exist_ok=True)
    archive=P/'clinical-backup.tgz'
    with archive.open('rb') as f:
        assert hashlib.file_digest(f,'sha256').hexdigest()=='71c2764ef02f153f83049b86372f3ba0b635357722a25628629e6de39a04a3b4'
    with tarfile.open(archive,'r|gz') as t:
        for m in t:
            k=re.fullmatch(r'private/results/(?:clinical_anchored_v1/clinical_fold|unified_fusion_210/clinical_mlp/fold)([1-5])/(tokens\.npz|manifest\.json|seed[0-9]+\.pt)',m.name)
            if k and m.isfile():
                (q/(k[1]+'_'+k[2])).write_bytes(t.extractfile(m).read())

def run():
    if not (q/'5_tokens.npz').exists():
        restore()
    rng=np.random.default_rng(7)
    eeg,ids,_,folds=load(20)
    ids=np.array(ids)[order]
    raw=zipfile.ZipFile(P/'AB_v3_results_private.zip')
    clinical=pd.DataFrame(rows(raw.read('reproduction/kit/clinical_raw_210.csv'))).set_index('subject_uid').loc[ids]
    names=['age','sex','motor','motor_missing']
    raw_c=clinical[names].replace('',np.nan).astype(float).to_numpy()
    assert np.array_equal(np.isnan(raw_c[:,2]),raw_c[:,3].astype(bool))
    data=np.load(root/'transfer.npz')
    preds={k:cat(k) for k in ['clinical','lead','residual']}
    effects={}
    log=[]
    alphas=np.logspace(-1,5,13)
    def put(key,values,store=None):
        if store is None: store=preds
        store.setdefault(key,np.full(len(y),np.nan))[test]=values
    for n in range(1,6):
        train,val,test=[np.flatnonzero(data['role'][n-1]==k) for k in range(3)]
        file=q/f'{n}_tokens.npz'
        assert sha(file.read_bytes())==json.loads((q/f'{n}_manifest.json').read_text())['cache']
        cache=np.load(file,allow_pickle=False)
        lookup={u:i for i,u in enumerate(cache['uid'])}
        ix=np.array([lookup[u] for u in ids])
        held=[]
        for k in range(4):
            a,b=cache[f'fit{k}'],cache[f'held{k}']
            assert set(a).isdisjoint(b) and set(np.r_[a,b])==set(ix[train])
            held.extend(b)
        assert sorted(held)==sorted(ix[train])
        base=cache['prediction'][ix].astype(float)
        anchor=base.mean(1)
        assert np.max(abs(anchor-data['B'][n-1]))<1e-5
        models=[torch.load(q/f'{n}_seed{seed}.pt',weights_only=True,map_location='cpu') for seed in cache['seeds']]
        params=models[0]['preprocessing']
        c=raw_c.copy()
        mu,sd=params['age']
        assert abs(mu-c[train,0].mean())<1e-4
        c[:,0]=(c[:,0]-mu)/sd
        for site in sorted(set(groups)):
            mu,sd=params['motor'][site][:2]
            assert abs(mu-np.nanmean(raw_c[train[groups[train]==site],2]))<1e-4
            c[groups==site,2]=np.nan_to_num((c[groups==site,2]-mu)/sd)
        def mlp(a):
            inp=torch.tensor(a,dtype=torch.float32)
            stack=[]
            for ck in models:
                w=ck['state_dict']
                def layer(v,key):
                    return torch.nn.functional.linear(v,w[key+'.weight'],w[key+'.bias'])
                z=layer(torch.nn.functional.gelu(layer(inp,'network.0')),'network.2')
                stack.append(layer(z,'head').flatten()+ck['center'])
            return torch.stack(stack,1).numpy()
        assert np.max(abs(mlp(c[test])-base[test]))<1e-5
        def scale(z):
            s=z[train].std(0)
            return (z-z[train].mean(0))/np.where(s>1e-10,s,1)
        X=scale(eeg[order])
        H=scale(cache['hidden'][ix].reshape(210,-1).astype(float))
        C=scale(c)
        def predict(key,Z,offset=None):
            if offset is None: offset=np.zeros(len(y))
            r=y-offset
            pred=grid(Z[train],r[train],Z[np.r_[val,test]],alphas)
            j=abs(pred[:len(val)]-r[val,None]).mean(0).argmin()
            put(key,pred[len(val):,j]+offset[test])
            log.append(dict(fold=n,model=key,alpha=alphas[j],parameters=Z.shape[1]+1))
            return alphas[j]
        predict('clinical_ridge',C)
        predict('direct',np.c_[C,X])
        predict('hidden',H,anchor)
        predict('full',np.c_[H,X],anchor)
        for name,Z,off in [('clinical',C,None),('lead',X,None),('direct',np.c_[C,X],None),('residual',X,anchor),('hidden',H,anchor),('full',np.c_[H,X],anchor)]:
            basis=np.linalg.svd(Z[train],full_matrices=False)[2][:4]
            predict('matched_'+name,scale(Z@basis.T),off)
        gram=C[train].T@C[train]
        predictable=C@np.linalg.solve(gram+np.eye(4),C[train].T@X[train])
        predict('orthogonal',scale(X-predictable),anchor)
        clalpha=next(v['alpha'] for v in log if v['fold']==n and v['model']=='clinical_ridge')
        coef=np.linalg.solve(gram+clalpha*np.eye(4),C[train].T@(y[train]-y[train].mean()))
        vals={}
        for mask in range(16):
            use=(mask & (1<<np.arange(4)))>0
            mixed=np.where(use,c[test,None,:],c[None,train,:])
            vals[mask]=mlp(mixed.reshape(-1,4)).reshape(len(test),len(train),10).mean((1,2))
        phis=[]
        for j,name in enumerate(names):
            bit=1<<j
            phi=sum((vals[k|bit]-vals[k])/(4*math.comb(3,k.bit_count())) for k in range(16) if not k&bit)
            phis.append(phi)
            put('shap_'+name,abs(phi),effects)
            put('coef_'+name,coef[j]/y[train].std(),effects)
            changes=[]
            for _ in range(50):
                a=c[test].copy()
                for site in sorted(set(groups)):
                    sel=np.flatnonzero(groups[test]==site)
                    a[sel,j]=rng.permutation(a[sel,j])
                changes.append(abs(y[test]-mlp(a).mean(1))-abs(y[test]-anchor[test]))
            put('perm_'+name,np.mean(changes,0),effects)
            Z=np.delete(C,j,axis=1)
            predict('remove_'+name,Z)
        assert np.max(abs(sum(phis)-(vals[15]-vals[0])))<1e-4
        for j,k in itertools.combinations(range(4),2):
            predict(names[j]+'__'+names[k],np.c_[C,scale((C[:,j]*C[:,k])[:,None])])
        put('spread',base[test].std(1),effects)
        gains=[]
        for seed in range(10):
            target=y-base[:,seed]
            ph=grid(X[train],target[train],X[np.r_[val,test]],alphas)
            j=abs(target[val,None]-ph[:len(val)]).mean(0).argmin()
            gains.append(abs(target[test])-abs(target[test]-ph[len(val):,j]))
        put('gain_sd',np.std(gains,0),effects)
        put('fraction_positive',(np.array(gains)>0).mean(0),effects)
    assert all(np.isfinite(a).all() for a in [*preds.values(),*effects.values()])
    save(log,'E01_config')
    pairs=[('clinical_ridge','lead'),('clinical_ridge','direct'),('clinical','hidden'),('clinical','full'),('residual','full'),('hidden','residual'),('direct','residual'),('residual','orthogonal')]
    pairs+= [('matched_clinical','matched_'+k) for k in ['lead','direct','residual','hidden','full']]
    compare(preds,pairs,'E01')
    compare(preds,[('clinical_ridge',k) for k in preds if k.startswith('remove_') or '__' in k],'E05_ablation')
    records=[];sub=[];diag=[]
    gain=abs(y-preds['clinical'])-abs(y-preds['residual'])
    for label,ix in parts():
        draws=boot(ix)
        for j,name in enumerate(names):
            v=effects['perm_'+name]
            lo,hi=np.quantile(v[draws].mean(1),[.025,.975])
            records.append(dict(group=label,feature=name,n=len(ix),shap=effects['shap_'+name][ix].mean(),perm=v[ix].mean(),lo=lo,hi=hi,beta=effects['coef_'+name][ix].mean()))
        spread=effects['spread']
        rho=spearmanr(spread[ix],gain[ix])
        f=effects['fraction_positive'][ix]
        diag.append(dict(group=label,n=len(ix),rho=rho.statistic,p=rho.pvalue,mean_seed_sd=effects['gain_sd'][ix].mean(),improve8=int(sum(f>=.8)),improve2_or_less=int(sum(f<=.2))))
        for high in [False,True]:
            ii=ix[(spread[ix]>np.median(spread[ix]))==high]
            sub.append(dict(group=label,high_sd=high,**paired(preds['clinical'],preds['residual'],ii,boot(ii))))
    save(records,'E05_importance')
    save(diag,'E03_stability',True)
    save(sub,'E04_spread',True)
    np.savez_compressed(root/'clinical_local.npz',**preds,**effects)
    print('Verified 50 anchor checkpoints, 5 cross-fit caches and SHAP additivity')
if __name__=='__main__':
    run()

