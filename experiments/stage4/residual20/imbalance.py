"""Exploratory development diagnostics only. Repeated patients stay within development blocks."""
from focus import *
df=pd.read_csv('focus_lock.csv')
rows=[];cohorts=[]
for row in df.itertuples():
    i=row.dev;ch=row.ch
    d=np.load(root/f'inner{ch:02d}_{i}'/'predictions.npz')
    idx=d['idx'];v=d['v'];anchor=y[idx]-v
    for name,key in [('original','locked_base_base'),('shared','oneMagnitude_base_base'),('expert',row.expert)]:
        q,p=d[key].mean(0).T
        for group in ['iowa','pd_eeg']:
            subset=groups[idx]==group
            cohorts.append(dict(ch=ch,dev=i,model=name,cohort=group,n=sum(subset),
                mean_residual=v[subset].mean(),under_rate=(v[subset]>0).mean(),
                predicted_up=(q[subset]>0).mean(),p_up=p[subset].mean(),p_sd=p[subset].std(),
                down_mistake=((q[subset]>0)&(v[subset]<0)).sum(),up_mistake=((q[subset]<0)&(v[subset]>0)).sum()))
            for truth in ['up','down']:
                sign=1 if truth=='up' else -1
                mask=subset&(sign*v>0)
                for outcome in ['hit','miss']:
                    jj=mask&((q*sign>0) if outcome=='hit' else (q*sign<=0))
                    rows.append(dict(ch=ch,dev=i,model=name,cohort=group,truth=truth,outcome=outcome,
                        n=sum(jj),mean_anchor=anchor[jj].mean(),mean_abs_residual=abs(v[jj]).mean(),
                        mean_p=p[jj].mean(),mean_size=abs(q[jj]).mean(),small=(abs(v[jj])<1).mean(),
                        uncertain=(abs(p[jj]-.5)<.1).mean(),classifier_up=(p[jj]>.5).mean()))
for key,values in [('bias',cohorts),('errors',rows)]:
    frame=pd.DataFrame(values)
    frame.to_csv('focus_'+key+'.csv',index=False,float_format='%.7g')
    print(frame.query("ch==20 and cohort=='pd_eeg'").groupby(['model']+(['truth','outcome'] if key=='errors' else [])).mean(numeric_only=True).drop(columns=['dev','ch']).round(3).to_string())
