"""Score each direction after all decisions and variants are frozen."""
from combine import learned,variants
from transfer_controls import *
def condition(source,masked):
    a=np.flatnonzero(groups==source);b=np.flatnonzero(groups!=source)
    x,s=features(20)
    path=root/f'transfer_{source}_{int(masked)}';path.mkdir(exist_ok=True)
    sig=digest([sha(k) for k in ['combine.py','distribution.py','transfer.py','E_selected.csv','decision.json']])
    if not (path/'run.json').exists():
        if masked:
            _,controls=read(root/('masked_'+source))
            anchor=controls['anchor'];assert np.array_equal(b,controls['idx'])
        else:anchor=old(source)['base']
        results={}
        for i in range(1,6):
            f=build(x,s,a,b,anchor[np.r_[a,b]],i,0,masked,True)
            if masked:
                expert,joint=controls[f'expert{i}'],controls[f'joint{i}']
            else:
                controls=old(source,i)
                assert np.array_equal(controls['idx'],b) and np.allclose(anchor[b],controls['base'])
                expert,joint=controls['seeds'],controls['joint_seeds']
            # Same selected profile may recur across several folds. fit() restores by profile hash.
            trial,configs=learned(f,path,dict(ch=20))
            trial.update(variants(trial,expert,joint))
            trial.update(Expert=expert,Joint=joint)
            for k,v in trial.items():results[f'{i}_{k}']=v
            print(source,masked,i,flush=True)
        def predict(x,t):return Ridge(alpha=1e4).fit(x[:len(a)],t).predict(x[len(a):])
        results.update(idx=b,base=anchor[b],Ridge=predict(f.x,f.r),EEG=predict(f.x,y[a])-anchor[b],
            Direct=predict(np.c_[f.x,f.c],y[a])-anchor[b],Clinical=np.zeros(len(b)))
        commit(path,results,dict(sig=sig))
    run,data=read(path);assert run['sig']==sig and np.array_equal(data['idx'],b)
    ref=np.mean([data[f'{i}_Expert'] for i in range(1,6)],axis=(0,1))
    r=y[b]-data['base'];g=groups[b];ix=boot(g)
    keys=[k[2:] for k in data.files if k.startswith('1_')]+['Ridge','Direct','EEG','Clinical']
    for k in keys:
        q=data[k] if k in data.files else np.mean([data[f'{i}_{k}'] for i in range(1,6)],axis=(0,1))
        yield dict(source=source,target=g[0],masked=masked,family=k,anchor_bias=r.mean(),**metrics(r,q,g,y[b]),**effect(r,q,ref,ix))
if __name__=='__main__':
    rows=[]
    for source in ['pd_eeg','iowa']:
        for masked in [False,True]:rows.extend(condition(source,masked))
    df=pd.DataFrame(rows)
    df.to_csv('transfer.csv',index=False,float_format='%.7g')
    print(df.pivot_table(index='family',columns=['source','masked'],values='mae').round(4).to_string())
