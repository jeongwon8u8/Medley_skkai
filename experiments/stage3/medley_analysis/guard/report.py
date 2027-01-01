"""Trusted analysis only. Emits aggregate data and no row-level data under results/."""
import sys,json,hashlib,zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr,rankdata,hypergeom
from baseline import P,load,rows
root=P/'analysis01'
dst=Path('../results/track')
dst.mkdir(parents=True,exist_ok=True)
rng=np.random.default_rng(2026)
names='delta_abs theta_abs alpha_abs beta_abs delta_rel theta_rel alpha_rel beta_rel theta_alpha slow_fast alpha_peak entropy'.split()
X,ids,y0,folds=load(20)
order=np.load(root/'local_order.npy')
input_data=np.load(root/'transfer.npz')
y=input_data['y']
assert np.all(y==y0[order])
s=input_data['S'].mean(1)
z=zipfile.ZipFile(P/'AB_v3_results_private.zip')
ref=pd.DataFrame(rows(z.read('reproduction/aligned/team_v3_20ch.csv'))).set_index('subject_uid').loc[np.array(ids)[order]]
groups=ref.cohort.to_numpy()
assert np.array_equal(y,ref.y_true.astype(float).values)
labels=['all']+sorted(set(groups))
def parts():
    for tag in labels:
        yield tag,np.where(np.ones(210,bool) if tag=='all' else groups==tag)[0]
D=[]
for k in range(1,6):
    file=root/f'fold{k}.npz'
    meta=json.loads(file.with_suffix('.json').read_bytes())
    assert meta['status']=='Backed Up' and meta['sha']==hashlib.sha256(file.read_bytes()).hexdigest()
    data=dict(np.load(file))
    assert np.array_equal(data['index'],np.where(input_data['role'][k-1]==2)[0])
    D.append(data)
idx=np.argsort(np.concatenate([d['index'] for d in D]))
def cat(name,axis=0):
    return np.take(np.concatenate([d[name] for d in D],axis=axis),idx,axis=axis)
def save(frame,name,adjust=False):
    df=pd.DataFrame(frame)
    if adjust:
        ix=df.p.argsort().to_numpy()
        df.loc[ix,'holm']=np.minimum(1,np.maximum.accumulate(df.p.to_numpy()[ix]*np.arange(len(ix),0,-1)))
    df.to_csv(dst/(name+'.csv'),index=False,float_format='%.7g')
def boot(ix):
    return np.column_stack([rng.choice(g,(10000,len(g))) for label in set_sorted if len(g:=ix[groups[ix]==label])])
set_sorted=sorted(set(groups))
def paired(u,v,ix,draw):
    a=abs(y-u);b=abs(y-v);d=(a-b)[ix]
    lo,hi=np.quantile((a-b)[draw].mean(1),[.025,.975])
    n=len(ix)
    extreme=sum(np.sum(abs((rng.integers(0,2,(1000,n),dtype=np.int8)*2-1)@d)>=abs(d.sum())-1e-10) for _ in range(100))
    return dict(n=n,mae0=a[ix].mean(),mae1=b[ix].mean(),gain=d.mean(),pct=100*d.mean()/a[ix].mean(),dz=d.mean()/d.std(ddof=1) if d.std()>0 else np.nan,median=np.median(d),lo=lo,hi=hi,p=(extreme+1)/100001)
def compare(preds,pairs,name):
    records=[]
    for tag,ix in parts():
        draw=boot(ix)
        for a,b in pairs:
            records.append(dict(group=tag,base=a,model=b,**paired(preds[a],preds[b],ix,draw)))
    save(records,name,True)
def main():
    preds={k:cat(k) for k in 'clinical lead spectral spectral_res residual both p32_spectral p32_lead p32_both mean'.split()}
    assert np.max(abs(preds['residual']-ref.ridge.astype(float).to_numpy()))<1e-6
    compare(preds,[('clinical',k) for k in preds if k!='clinical']+[('residual',k) for k in ['spectral_res','both','mean']]+[('p32_lead','p32_spectral'),('p32_lead','p32_both')],'E10')
    hp=[]
    for k in D[0]:
        if k.startswith('hp_'):
            for i,d in enumerate(D):
                hp.append(dict(model=k[3:],fold=i+1,alpha=d[k][0],df=d[k][1]))
    save(hp,'regularization')
    probe=[];effects=[];ctrl=[];assoc=[]
    channels=json.loads(zipfile.ZipFile(P/'LEAD_features_comparison_private.zip').read('FEATURE_MANIFEST.json'))['files']['fast_features/v3/lead_common_20/features_all.npz']['channels']
    b=preds['clinical'];r=y-b;m=preds['residual']-b;gain=abs(r)-abs(r-m)
    for tag,ix in parts():
        draw=boot(ix)
        err=abs(r-m)
        shuffled=abs(cat('shuffle',1)[:,ix]-y[ix]).mean(1)
        ctrl.append(dict(group=tag,n=len(ix),mae=err[ix].mean(),shuffle=shuffled.mean(),shuffle_sd=shuffled.std(ddof=1),mean_replaced=abs(y[ix]-preds['mean'][ix]).mean(),**{'PC'+k:abs(x[ix]).mean() for k,x in zip(['1_8','9_32','tail'],cat('pc_effect',1))}))
        for j,ch in enumerate(channels):
            drop=abs(y-cat('drop'+str(j)))-err
            perm=abs(y-cat('perm'+str(j),1)).mean(0)-err
            dl,dh=np.quantile(drop[draw].mean(1),[.025,.975])
            pl,ph=np.quantile(perm[draw].mean(1),[.025,.975])
            effects.append(dict(group=tag,channel=ch,leapd=int(ch in 'P8 CP1 CP2 P6 O2 P4 F4'.split()),drop=drop[ix].mean(),drop_lo=dl,drop_hi=dh,perm=perm[ix].mean(),perm_lo=pl,perm_hi=ph,abs_shap=abs(cat('effect'+str(j))[ix]).mean(),coef_norm=np.mean([d['norm'+str(j)] for d in D])))
        for k in D[0]:
            if not (k.startswith(('ols_','ridge_')) or k=='mean_probe'):continue
            q=cat(k)
            for j,key in enumerate(names):
                target=s[ix,j];p=q[ix,j]
                probe.append(dict(group=tag,model=k,feature=key,r2=1-np.sum((p-target)**2)/np.sum((target-target.mean())**2),mae=abs(p-target).mean(),rho=spearmanr(p,target).statistic))
        for j,key in enumerate(names):
            a=s[:,j]
            aa=rankdata(a[draw],axis=1);aa-=aa.mean(1,keepdims=True)
            for target,q in [('MoCA',y),('residual',r),('correction',m),('gain',gain),('abs_correction',abs(m))]:
                rr=spearmanr(a[ix],q[ix])
                bb=rankdata(q[draw],axis=1);bb-=bb.mean(1,keepdims=True)
                rho=(aa*bb).sum(1)/np.sqrt((aa*aa).sum(1)*(bb*bb).sum(1))
                lo,hi=np.quantile(rho,[.025,.975])
                assoc.append(dict(group=tag,feature=key,target=target,rho=rr.statistic,lo=lo,hi=hi,p=rr.pvalue))
    save(probe,'E07');save(effects,'E08');save(ctrl,'E12');save(assoc,'E06',True)
    print('Ridge verified. Fold compute seconds',sum(float(d['seconds']) for d in D))
if __name__=='__main__':
    main()
