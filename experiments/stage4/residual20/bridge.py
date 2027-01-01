"""Dataset v3 only. Aligned Fixed Main controls without outer outcomes."""
from study import *
from dscore import metrics
import pandas as pd
from scipy.special import expit
sys.path.insert(0,str(Path(__file__).resolve().parents[3]/'src'))
from codl.fusion.montage import design,Residual
raw={r['subject_uid']:r for r in rows(archive.read('reproduction/kit/clinical_raw_210.csv'))}
C=np.array([[float(raw[k][s] or 'nan') for s in ['age','sex','motor']] for k in ids])
cfg=json.loads(Path('../novel_fusion/phase5.json').read_text())
alphas=np.logspace(-1,5,13)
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
            x=load(ch)[0]
            val=prepare(x,a,b,y[a]-anchor[a],y[b]-anchor[b])
            predictions,_=solve([val])
            for name,q in predictions.items():
                audit.append(dict(dev=i,ch=ch,version=3,model=name,val_mae=abs(val[2]-q).mean()))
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
        if file.exists():
            with np.load(file) as prior:
                assert all(np.allclose(out[k],prior[k]) for k in out)
        else:
            np.savez_compressed(file,**out)
    df=pd.DataFrame(audit)
    df.to_csv('phase5_v3_validation.csv',index=False,float_format='%.9g')
    print(df.groupby(['ch','model']).val_mae.mean())
    df=pd.DataFrame(results)
    df.to_csv('phase5_inner.csv',index=False,float_format='%.8g')
    print(df[df.cohort=='all'].groupby(['ch','model'])[['mae','direction','objective']].mean())
