"""Post-run provenance and paired diagnostics. Outputs are aggregate only."""
from common import *
from scipy.stats import spearmanr
checks=[];bytrial=[];pair=[]
for stage in ['A','B','C','D','E','F20','F7']:
    for i in range(1,6):
        path=root/f'{stage}_{i}'
        m,d=read(path)
        assert m['status']=='Completed'
        checks.append(dict(stage=stage,dev=i,seconds=m['seconds'],files=len(m['hashes']),signature=m['sig'],verified=True))
        if stage not in ['F7','F20']:continue
        ch=int(stage[1:]);prior,old=ref(ch,i);idx=prior['idx'];v=prior['v']
        assert np.array_equal(idx,np.concatenate([d[f'{j}_idx'] for j in range(4)]))
        q=old['Expert'].mean(0)
        a,b,c=[np.concatenate([d[f'{j}_{k}'] for j in range(4)],1).mean(0) for k in ['weightLog','quantile','consensus']]
        for name,mask in [('small',abs(v)<1),('medium',(abs(v)>=1)&(abs(v)<3)),('large',abs(v)>=3),
                          ('disagree',a*b<0),('agree',a*b>=0),('pd',groups[idx]=='pd_eeg'),('iowa',groups[idx]=='iowa')]:
            gain=abs(v-q)-abs(v-c)
            bytrial.append(dict(ch=ch,dev=i,bucket=name,count=mask.sum(),mae_prior=abs(v-q)[mask].mean(),
                mae_new=abs(v-c)[mask].mean(),gain=gain[mask].mean(),contribution=gain[mask].sum()/len(v),
                direction_prior=(q[mask]*v[mask]>0).mean(),direction_new=(c[mask]*v[mask]>0).mean()))
        if ch==20:
            for j in range(4):
                w=cache('inner01',i,j)
                z=np.load(root/f'B_{i}'/f'base{j}.npz')['pair'][126:]
                delta=z[:,1]-z[:,0];target=w['v']
                pair.append(dict(dev=i,inner=j,sign_hit=(delta*target>0).mean(),
                    magnitude=spearmanr(abs(delta),abs(target)).statistic,signed=spearmanr(delta,target).statistic))
for path in sorted(root.glob('masked_*'))+sorted(root.glob('transfer_*')):
    run,d=read(path);checks.append(dict(stage=path.name,files=len(run['hashes']),signature=run['sig'],verified=True))
for k,rows in [('verification',checks),('buckets',bytrial),('difference',pair)]:
    pd.DataFrame(rows).to_csv(k+'.csv',index=False,float_format='%.8g')
print(pd.DataFrame(checks).groupby('stage')[['seconds','files']].sum().round(2))
print(pd.DataFrame(bytrial).query('ch==20').groupby('bucket').mean().round(4).to_string())
print(pd.DataFrame(pair).mean().round(4))
