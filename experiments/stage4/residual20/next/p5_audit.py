"""Only aggregates leave private storage. Paired estimates within each development set."""
from p4_run import *
stages=['P5K','P5Cal','P5A','P5T','P5R','P5B','P5F20','P5F7']
checks=[];tables=[];paired=[];tail=[]
for stage in stages:
    ch=7 if stage=='P5F7' else 20
    target=private/'P5_verified' if stage.startswith('P5F') else private
    trial=pd.read_csv(stage+'_details.csv')
    summary=pd.read_csv(stage+'_summary.csv')
    np.testing.assert_allclose(trial.groupby('key').mae.mean()[summary.key],summary.mae,atol=1e-6)
    tables.append(summary.assign(stage=stage,ch=ch))
    for i in range(1,6):
        d,arr=ref(ch,i);idx=d['idx'];r=d['v'];ix=boot(groups[idx])
        parts=[];files=0;seconds=0
        for j in range(4):
            folder=target/f'{stage}_{i}_{j}'
            m,z=read(folder);parts.append(z)
            assert m['status']=='Completed' and np.array_equal(z['idx'],idx[42*j:42*j+42])
            seconds+=m['seconds'];files+=len(m['hashes'])
            if stage.startswith('P5F'):
                folder=private/f'P5{"stack" if ch==20 else "seven"}_{i}_{j}'
                m,_=read(folder);files+=len(m['hashes'])
            for p in folder.glob('*/run.json'):
                m,_=read(p.parent);files+=len(m['hashes'])
        assert len(set(idx))==168 and set(idx).isdisjoint(folds[i-1][2])
        checks.append(dict(stage=stage,dev=i,files=files,seconds=seconds))
        concat=lambda key:np.concatenate([part[key] for part in parts],1).mean(0)
        base=np.concatenate([read(private/f'P4L{ch}_{i}_{j}')[1]['fixed10'] for j in range(4)],1).mean(0)
        for row in trial[trial.dev==i].itertuples():
            k=row.key;q=arr['Expert'].mean(0) if k=='Expert' else concat(k)
            for field,value in metrics(r,q,groups[idx],y[idx]).items():assert abs(getattr(row,field)-value)<1e-6
            err=abs(r-q);referr=abs(r-base);delta=referr-err
            tail.append(dict(stage=stage,key=k,dev=i,p95=np.quantile(err,.95),above5=(err>5).mean(),harm1=(err-abs(r)>1).mean()))
            if stage.startswith('P5F'):
                paired.append(dict(ch=ch,key=k,dev=i,**effect(r,q,base,ix),better=(delta>1e-7).mean(),
                    worse=(delta< -1e-7).mean(),median=np.median(delta),pd=delta[groups[idx]=='pd_eeg'].mean(),iowa=delta[groups[idx]=='iowa'].mean()))
full=pd.concat(tables,ignore_index=True).merge(pd.DataFrame(tail).groupby(['stage','key']).mean().drop(columns='dev').reset_index(),on=['stage','key'])
front=[]
for ch,d in full.groupby('ch'):
    for metric in ['direction','balanced','up','down','improved','coverage','r2','pearson','spearman','wrong','over','magnitude','hard','hard_down','pd','iowa','rmse','p95','above5','harm1','seed_sd','fold_sd']:
        sign=1 if metric in ['direction','balanced','up','down','improved','coverage','r2','pearson','spearman'] else -1
        a=d[d.seeds==10] if metric=='seed_sd' else d
        s=a.assign(value=a[metric]*sign).sort_values(['mae','value'],ascending=[True,False])
        s=s[s.value>s.value.cummax().shift(fill_value=-np.inf)]
        front.append(s[['stage','key','ch','mae','seeds']].assign(metric=metric,score=s.value*sign))
for file,df in [('all',full),('paired',pd.DataFrame(paired)),('checks',pd.DataFrame(checks)),('pareto',pd.concat(front))]:
    df.to_csv('phase5_'+file+'.csv',index=False,float_format='%.8g')
print(len(full),sum(v['files'] for v in checks))
print(pd.DataFrame(paired).query("ch==20 and key in ['MAE10','Balance10']")[['key','dev','gain','dz','lo','hi','better','worse']].round(5).to_string(index=False))
