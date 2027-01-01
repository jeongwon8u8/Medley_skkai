"""Verify local archives after evaluation and export non-identifying quality checks only."""
from final_eval import *
summary=[];pairs=[];direction_rows=[]
rng=np.random.default_rng(1140)
for tag in ['outer','pd_eeg','iowa']:
    cache={}
    for ch in [7,20]:
        for i in range(1,6):
            path=root/(tag+'_'+str(ch)+'_'+str(i)+'_'+runid[:8])
            run=verify(path)
            assert run['lock']==decision['config_hash']
            summary.append(dict(scope=tag,ch=ch,fold=i,seconds=run['seconds'],artifacts=len(run['hashes']),verified=True))
        cache[ch]=records(ch,None if tag=='outer' else tag)
    assert np.array_equal(cache[7]['idx'],cache[20]['idx']) and np.allclose(cache[7]['base'],cache[20]['base'])
    idx=cache[7]['idx'];g=groups[idx];base=cache[7]['base'];v=y[idx]-base
    boot=np.column_stack([rng.choice(np.where(g==t)[0],(10000,sum(g==t))) for t in np.unique(g)])
    for model in ['ridge','joint','expert']:
        q7=cache[7][model];q20=cache[20][model]
        for ch,q in [(7,q7),(20,q20)]:
            if tag!='outer':continue
            for group in np.unique(g):
                for s in [-1,1]:
                    mask=(g==group)&(v*s>0)
                    direction_rows.append(dict(ch=ch,model=model,cohort=group,direction='up' if s==1 else 'down',
                        n=mask.sum(),hits=(q[mask]*s>0).sum(),mean_residual=v[mask].mean(),mean_anchor=base[mask].mean(),
                        median_magnitude=np.median(abs(v[mask])),recall=(q[mask]*s>0).mean(),size=abs(q[mask]).mean(),
                        harm=np.maximum(abs(v[mask]-q[mask])-abs(v[mask]),0).mean()))
        gain=abs(v-q7)-abs(v-q20)
        acc=(q20*v>0).astype(float)-(q7*v>0)
        low,high=np.quantile(np.stack([gain,acc])[:,boot].mean(2),[.025,.975],axis=1)
        pairs.append(dict(scope=tag,model=model,advantage20=gain.mean(),low=low[0],high=high[0],
                          direction20=acc.mean(),dir_low=low[1],dir_high=high[1]))
for file,rows in [('artifacts',summary),('channels',pairs),('directions',direction_rows)]:
    pd.DataFrame(rows).to_csv('final_'+file+'.csv',float_format='%.8g',index=False)
print('Checked',len(summary),'runs')
print(pd.DataFrame(pairs).head(3).round(4).to_string(index=False))
