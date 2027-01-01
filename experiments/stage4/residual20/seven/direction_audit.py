"""Fold/seed audit and paired diagnostics for inner-validation predictions only."""
from dscore import *
def audit(tag):
    selected=pd.read_csv(tag+'_selected.csv')
    rows=[];paired=[];settings=[]
    rng=np.random.default_rng(2121)
    for i in range(1,6):
        run,r,g,preds=load(tag,i,tag=='D07')
        for name,c in (run['profiles'].items() if isinstance(run['profiles'],dict) else enumerate(run['profiles'])):
            settings.append(dict(dev=i,trial=name,config=json.dumps(c,separators=(',',':'),sort_keys=True)))
        for name,vals in preds.items():
            for j,idx in enumerate(np.split(np.arange(len(r)),4)):
                for k,x in enumerate(vals):
                    q=x[idx,0]
                    rows.append(dict(dev=i,inner=j,trial=name,seed=7+10*k if len(vals)>1 else -1,
                        mae=abs(r[idx]-q).mean(),direction=(q*r[idx]>0).mean(),coverage=(abs(q)>1e-8).mean()))
        pick=selected[selected.dev==i]
        chosen={t.model:preds[t.trial].mean(0)[:,0] for t in pick.itertuples()}
        indexes=np.column_stack([rng.choice(np.where(g==t)[0],(5000,sum(g==t))) for t in np.unique(g)])
        for ref in ['R56','tuned_joint']+(['locked'] if tag=='G07' else []):
            for name,q in chosen.items():
                if name==ref:continue
                a=chosen[ref]
                delta=abs(r-a)-abs(r-q)
                acc=(r*q>0).astype(float)-(r*a>0)
                diff=np.array([delta,acc])
                bounds=np.quantile(diff[:,indexes].mean(2),[.025,.975],axis=1)
                paired.append(dict(dev=i,model=name,ref=ref,mae_gain=delta.mean(),mae_lo=bounds[0,0],
                    mae_hi=bounds[1,0],direction_gain=acc.mean(),dir_lo=bounds[0,1],dir_hi=bounds[1,1],
                    fold_wins=sum((delta.reshape(4,-1).mean(1)>0)&(acc.reshape(4,-1).mean(1)>0))))
    for suffix,values in [('inner',rows),('paired',paired),('config',settings)]:
        pd.DataFrame(values).to_csv(tag+'_'+suffix+'.csv',index=False,float_format='%.7g')
    print(tag,'verified',len(rows))
for t in sys.argv[2:]:audit(t)
