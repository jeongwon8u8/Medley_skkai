"""Freeze only from v3 development archives."""
from focus import *
rows=[];selected=[];runs=[];configs=[];diagnostics=[];seedlog=[]
for ch in [7,20]:
    for i in range(1,6):
        path=root/f'inner{ch:02d}_{i}'
        meta=verify(path);assert meta['sig']==signature
        pred=np.load(path/'predictions.npz')
        rows.extend(meta['results'])
        cfg=meta['config']
        v=pred['v'];g=groups[pred['idx']]
        home=Path('seven') if ch==7 else Path('.')
        joint=json.loads(pd.read_csv(home/f'V{ch:02d}_configs.csv').query("model=='tuned_joint' and dev==@i").iloc[0].config)
        win=min([r for r in meta['results'] if r['head'] in ['locked','oneMagnitude']],key=lambda r:r['J'])
        configs.append(dict(ch=ch,dev=i,expert=win['key'],config=json.dumps(dict(cfg,single=int(win['head']=='oneMagnitude')),sort_keys=True),joint=json.dumps(joint,sort_keys=True),seconds=meta['seconds']))
        for name,key in [('ridge','ridge_base_base'),('joint','joint_base_base'),('expert',win['key']),('original','locked_base_base'),('shared','oneMagnitude_base_base')]:
            q,p=pred[key].transpose(2,0,1)
            s=score(v,q,p)
            for j in range(1 if name=='ridge' else len(q)):
                seedlog.append(dict(ch=ch,dev=i,model=name,seed=7+10*j if name!='ridge' else -1,**metrics(v,q[j],p[j])))
            q=q.mean(0);p=p.mean(0)
            for group in ['pd_eeg','iowa']:
                mask=g==group
                s[group]=abs(v[mask]-q[mask]).mean()
                for sign in [-1,1]:
                    idx=mask&(v*sign>0);r=v[idx];z=q[idx];pr=p[idx]
                    diagnostics.append(dict(ch=ch,dev=i,model=name,group=group,truth='down' if sign<0 else 'up',
                        n=len(r),abs_mean=abs(r).mean(),abs_median=np.median(abs(r)),q25=np.quantile(abs(r),.25),q75=np.quantile(abs(r),.75),
                        up_probability=pr.mean(),p10=np.quantile(pr,.1),p90=np.quantile(pr,.9),
                        incorrect=int(sum(z*sign<=0)),recall=(z*sign>0).mean(),wrong_cost=abs(z[z*sign<0]).sum()/len(z),
                        small_rate=(abs(r)<1).mean(),near_half=(abs(pr-.5)<.1).mean(),correction=abs(z).mean()))
            selected.append(dict(ch=ch,dev=i,model=name,**s))
df=pd.DataFrame(selected)
board=[]
for ch in [7,20]:
    base=df[(df.ch==ch)&(df.model=='ridge')].set_index('dev')
    for name in ['ridge','joint','expert']:
        sub=df[(df.ch==ch)&(df.model==name)].set_index('dev')
        wins=sum((sub.mae<base.mae)&(sub.balanced>base.balanced))
        avg=sub.mean(numeric_only=True).to_dict()
        ok=bool(wins>=4 and base.mae.mean()-sub.mae.mean()>=.02 and sub.direction.mean()>base.direction.mean()
            and max((sub[c]-base[c]).mean() for c in ['pd_eeg','iowa'])<=.05 and sub.sd.mean()<=.06)
        board.append(dict(model=name,wins=wins,eligible=ok,**avg))
ranking=pd.DataFrame(board).sort_values('J')
pool=ranking[ranking.eligible]
primary='20-ridge' if pool.empty else str(int(pool.iloc[0].ch))+'-'+pool.iloc[0].model
for k,arr in dict(trials=rows,selected=df,lock=configs,diagnostics=diagnostics,ranking=ranking,seeds=seedlog).items():
    pd.DataFrame(arr).to_csv('focus_'+k+'.csv',index=False,float_format='%.8g')
print(ranking[['ch','model','mae','direction','balanced','sd','wrong','J','wins','eligible']].round(4).to_string(index=False))
print(primary)
Path('focus_decision.json').write_text(json.dumps(dict(primary=primary,signature=signature,config_hash=hashlib.sha256(Path('focus_lock.csv').read_bytes()).hexdigest()),indent=2))
