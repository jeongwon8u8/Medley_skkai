"""Only paired inner predictions. F20 / outer labels are never read."""
from dscore import metrics
from study import private,groups
import numpy as np,pandas as pd,json
from scipy.special import expit
from pathlib import Path
rows=[];pairs=[];chosen={};index={}
for ch in ['20','07']:
    home=Path('.') if ch=='20' else Path('seven')
    root=private.parent/('res'+ch)
    for i in range(1,6):
        def data(tag):return np.load(root/f'{tag}{ch}_{i}.npz')
        def join(d,k):return np.concatenate([d[f'{j}_{k}'] for j in range(4)])
        d=data('L')
        v=join(d,'v');b=join(d,'idx')
        if i in index:
            assert np.array_equal(b,index[i][0]) and np.array_equal(v,index[i][1])
        else:index[i]=b,v
        g=groups[b]
        pred={}
        for k in ['R56','R1','H56','W0','MAE','Huber','L1','A3_56','scale','region','harm_sign','EN','spec']:
            arr=join(d,k)
            trial=int(abs(v[:,None]-arr).mean(0).argmin())
            p=arr[:,trial]
            pred[k]=(p,expit(p),str(trial))
        for tag,models in [('G',['locked','tuned_joint']),('D',['D4','D8','logistic','fixed','majority']),('T',['D3linear'])]:
            selected=pd.read_csv(home/(tag+ch+'_selected.csv'))
            src=data(tag)
            assert np.array_equal(join(src,'idx'),b)
            for name in models:
                key=selected[(selected.dev==i)&(selected.model==name)].trial.item()
                if name=='tuned_joint':
                    vv=data('V')
                    assert np.array_equal(join(vv,'idx'),b) and np.array_equal(join(vv,'v'),v)
                    p=join(vv,key)[:,0].mean(1);prob=expit(p)
                else:
                    p,prob=np.concatenate([src[f'{j}_{key}'] for j in range(4)],1).mean(0).T
                pred[name]=(p,prob,key)
        pred['D4_fixed_alpha']=pred.pop('fixed')
        controls=np.load(private/f'P20_{i}.npz')
        assert np.array_equal(controls['idx'],b) and np.allclose(controls['v'],v)
        for key in ['originalRidge','fixed','fixedGroup']:
            p=controls[str(int(ch))+'_'+key]
            pred[key]=(p,expit(p),str(controls[str(int(ch))+'_choice'].tolist()))
        for name,(p,prob,key) in pred.items():
            chosen[(int(ch),i,name)]=p
            for group in ['all','pd_eeg','iowa']:
                j=(g==group) if group!='all' else np.ones(len(v),bool)
                rows.append(dict(ch=int(ch),dev=i,model=name,trial=key,cohort=group,**metrics(v[j],p[j],prob[j])))
df=pd.DataFrame(rows)
df.to_csv('channels_folds.csv',float_format='%.7g',index=False)
means=df.groupby(['ch','model','cohort']).mean(numeric_only=True).drop(columns='dev').reset_index()
means.to_csv('channels_cohorts.csv',float_format='%.7g',index=False)
allrows=df.query("cohort=='all'")
board=means.query("cohort=='all'").copy()
for k in ['mae','direction','objective']:
    board=board.merge(allrows.groupby(['ch','model'])[k].std().rename(k+'_sd').reset_index())
board=board.sort_values('objective')
board.to_csv('channels_rank.csv',float_format='%.7g',index=False)
print(board[['ch','model','objective','mae','direction','balanced','mae_sd']].head(12).round(4).to_string(index=False))
rng=np.random.default_rng(713)
for i in range(1,6):
    b,v=index[i];g=groups[b]
    ix=np.column_stack([rng.choice(np.where(g==t)[0],(5000,sum(g==t))) for t in np.unique(g)])
    for name in board.model.unique():
        a=chosen[7,i,name];q=chosen[20,i,name]
        gain=abs(v-q)-abs(v-a);acc=(a*v>0).astype(float)-(q*v>0)
        lo,hi=np.quantile(np.stack([gain,acc])[:,ix].mean(2),[.025,.975],axis=1)
        pairs.append(dict(dev=i,model=name,mae_gain7=gain.mean(),lo=lo[0],hi=hi[0],
            acc_gain7=acc.mean(),dir_lo=lo[1],dir_hi=hi[1]))
pd.DataFrame(pairs).to_csv('channels_paired.csv',float_format='%.7g',index=False)
