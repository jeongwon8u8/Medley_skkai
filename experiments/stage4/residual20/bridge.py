"""Phase 5 provenance audit and aligned inner controls. No new outer ranking."""
from study import *
from dscore import metrics
import tarfile,pandas as pd
from scipy.special import expit
sys.path.insert(0,str(Path(__file__).resolve().parents[3]/'src'))
from codl.fusion.montage import design,Residual
raw={r['subject_uid']:r for r in rows(archive.read('reproduction/kit/clinical_raw_210.csv'))}
C=np.array([[float(raw[k][s] or 'nan') for s in ['age','sex','motor']] for k in ids])
old=tarfile.open(P/'phase5_locked_fusion_1222.tar.gz')
saved=rows(old.extractfile('full/private.csv').read())
cfg=json.loads(Path('../novel_fusion/phase5.json').read_text())
alphas=np.logspace(-1,5,13)
def source(ch,ver):
    lead=zipfile.ZipFile(P/'LEAD_features_comparison_private.zip')
    name='lead_leapd_7' if ch==7 else 'lead_common_20'
    key=f'fast_features/v{ver}/{name}/features_all.npz'
    blob=lead.read(key)
    assert hashlib.sha256(blob).hexdigest()==json.loads(lead.read('FEATURE_MANIFEST.json'))['files'][key]['sha256']
    ar=np.load(io.BytesIO(blob))
    return ar['features'].astype(float)[[list(ar['uids']).index(k) for k in ids]]
def prepare(x,a,b,r,v):
    n=len(a);ab=np.r_[a,b]
    e=std(x[ab],n)
    c=C.copy()
    for cohort in np.unique(groups):
        values=c[a[groups[a]==cohort],2]
        mask=groups==cohort
        c[mask,2]=np.nan_to_num((c[mask,2]-np.nanmean(values))/np.nanstd(values))
    z,state=design(e,c[ab],n,8)
    return e,r,v,z,grid(e[:n],r,e[n:],alphas),state
def solve(batch):
    v=np.concatenate([x[2] for x in batch])
    best=lambda a:int(abs(v[:,None]-a).mean(0).argmin())
    rr=np.concatenate([x[4] for x in batch])
    k=best(rr);alpha=alphas[k]
    models=[Residual(x[0],x[1],alpha) for x in batch]
    def blocks(t,prof):
        return np.concatenate([m.fit(x[3],alpha,t,mode='fixed',profile=prof).prediction[m.n:] for m,x in zip(models,batch)])
    shared=np.stack([blocks(t,None) for t in cfg['interaction_grid']],1)
    j=best(shared);t=cfg['interaction_grid'][j]
    grouped=np.stack([blocks(t,u) for u in cfg['profiles']],1)
    l=best(grouped)
    return dict(originalRidge=rr[:,k],fixed=shared[:,j],fixedGroup=grouped[:,l]),[k,j,l]
if __name__=='__main__':
    results=[];audit=[];comparisons=[]
    for i,(a,b,h) in enumerate(folds,1):
        out={}
        anchor=data['B'][i-1,ix]
        for ch in [7,20]:
            x=source(ch,3)
            assert np.array_equal(x,load(ch)[0])
            historical=np.load(io.BytesIO(old.extractfile(f'full/fusion_{ch}_{i}.npz').read()))
            for ver in [1,3]:
                xx=source(ch,ver)
                f=prepare(xx,a,np.r_[b,h],y[a]-anchor[a],y[b]-anchor[b])
                pack=[(*f[:4],f[4][:len(b)],f[-1])]
                # Fit and select on train/validation only. Apply selected parameters separately.
                val=prepare(xx,a,b,y[a]-anchor[a],y[b]-anchor[b])
                preds,(k,j,l)=solve([val])
                basis_delta=np.max(abs(abs(f[-1]['basis'])-abs(historical['basis'])))
                for name,q in preds.items():
                    entry=dict(dev=i,ch=ch,version=ver,model=name,val_mae=abs(val[2]-q).mean(),basis_abs_diff=basis_delta)
                    if ver==1:
                        m=Residual(f[0],f[1],alphas[k])
                        if name=='originalRidge':p=f[4][-42:,k]
                        else:
                            p=m.fit(f[3],alphas[k],cfg['interaction_grid'][j],mode='fixed',
                               profile=None if name=='fixed' else cfg['profiles'][l]).prediction[-42:]
                        label={'fixedGroup':'fixed_group','originalRidge':'ridge'}.get(name,name)
                        byid={row['uid']:row for row in saved if row['ch']==str(ch) and row['model']==label}
                        prior=np.array([float(byid[ids[t]]['prediction']) for t in h])
                        entry.update(saved_oof=abs(y[h]-prior).mean(),replay_oof=abs(y[h]-anchor[h]-p).mean(),
                            max_error=max(abs(prior-anchor[h]-p)),anchor_diff=max(abs(anchor[t]-float(byid[ids[t]]['base'])) for t in h))
                    audit.append(entry)
            inner=[cache('inner01',i,j) for j in range(4)]
            batch=[prepare(x,w['a'],w['idx'],w['r'],w['v']) for w in inner]
            preds,choice=solve(batch)
            target=np.concatenate([w['v'] for w in inner])
            idx=np.concatenate([w['idx'] for w in inner])
            out['idx']=idx;out['v']=target;out[str(ch)+'_choice']=choice
            for name,q in preds.items():
                out[str(ch)+'_'+name]=q
                for cohort in ['all','pd_eeg','iowa']:
                    sel=np.ones(len(idx),bool) if cohort=='all' else groups[idx]==cohort
                    results.append(dict(ch=ch,dev=i,model=name,cohort=cohort,**metrics(target[sel],q[sel],expit(q[sel]))))
        file=private/f'P20_{i}.npz'
        np.savez_compressed(file,**out)
    df=pd.DataFrame(audit)
    df.to_csv('phase5_replay.csv',index=False,float_format='%.9g')
    print(df.groupby(['version','ch','model']).agg(dict(val_mae='mean',saved_oof='mean',replay_oof='mean',max_error='max',anchor_diff='max',basis_abs_diff='max')).round(7).to_string())
    df=pd.DataFrame(results)
    df.to_csv('phase5_inner.csv',index=False,float_format='%.8g')
    print(df[df.cohort=='all'].groupby(['ch','model'])[['mae','direction','objective']].mean())
