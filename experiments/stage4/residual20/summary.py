"""All scores are inner-validation summaries only. No outer test labels."""
import sys,json
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from study import private,groups
def score(v,q,g):
    e=abs(v-q);h=abs(v)-e
    good=q*v>0
    return dict(mae=e.mean(),gain=h.mean(),win=(h>1e-8).mean(),size=abs(q).mean(),
                direction=good.mean(),overshoot=(good&(abs(q)>2*abs(v))).mean(),
                harm=(h< -1e-8).mean(),pd=e[g=='pd_eeg'].mean(),iowa=e[g=='iowa'].mean())
def read(stage,i):
    d=np.load(private/f'{stage}_{i}.npz',allow_pickle=False)
    join=lambda k:np.concatenate([d[f'{j}_{k}'] for j in range(4)])
    v=join('v');b=join('idx');g=groups[b]
    keys=json.loads(str(d['0_config'])).keys()
    return d,v,b,g,{k:join(k) for k in keys},join('ratio')
def summarize(stages):
    rows=[];ratio=[];single=[]
    for i in range(1,6):
        d,v,b,g,p,z=read('L20',i)
        for stage in stages:
            if stage=='L20':continue
            dd,vv,bb,gg,pp,zz=read(stage,i)
            assert np.array_equal(b,bb) and np.array_equal(v,vv)
            p.update(pp)
        p['anchor']=np.zeros((len(v),1))
        ref=p['R56']
        ref=ref[:,abs(v[:,None]-ref).mean(0).argmin()]
        base=score(v,ref,g)
        for key,vals in p.items():
            avg=vals.mean(-1) if vals.ndim==3 else vals
            k=int(abs(v[:,None]-avg).mean(0).argmin())
            q=avg[:,k]
            s=score(v,q,g)
            fold=(abs(v-q)-abs(v-ref)).reshape(4,-1).mean(1)
            ok=(fold.mean()<=-.02 and (fold< -1e-8).sum()>=3 and np.sort(fold)[1:].mean()<0 and
                max(s[t]-base[t] for t in ['pd','iowa'])<=.05)
            rows.append(dict(outer_train=i,model=key,trial=k,delta=fold.mean(),wins=(fold< -1e-8).sum(),passed=int(ok),**s))
            if vals.ndim==3:
                for seed,pred in enumerate(vals[:,k].T):
                    single.append(dict(outer_train=i,model=key,trial=k,seed=7+seed*10,**score(v,pred,g)))
            if key!='anchor':
                h=abs(v)-abs(v-q)
                ratio.append(dict(outer_train=i,model=key,rho_q=spearmanr(z,q).statistic,rho_gain=spearmanr(z,h).statistic,
                    wrong_loss=(-h[q*v<0]).sum()/len(h),excess_loss=(-h[(q*v>0)&(h<0)]).sum()/len(h)))
    tag=stages[-1]
    df=pd.DataFrame(rows)
    df.to_csv(tag+'_folds.csv',index=False,float_format='%.7g')
    if single:pd.DataFrame(single).to_csv(tag+'_seed.csv',index=False,float_format='%.7g')
    pd.DataFrame(ratio).groupby('model').mean().drop(columns='outer_train').to_csv(tag+'_diagnostic.csv',float_format='%.7g')
    t=df.groupby('model').mean().drop(columns=['trial','outer_train']).sort_values('mae')
    t.passed=df.groupby('model').passed.sum()
    t.to_csv(tag+'_metrics.csv',float_format='%.7g')
    print(t[['mae','delta','passed','win','size','overshoot','pd','iowa']].round(4).to_string())
if __name__=='__main__':summarize(sys.argv[2:])
