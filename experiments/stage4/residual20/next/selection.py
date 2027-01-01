"""Rule applied symmetrically to 10-seed channel summaries without any original outer metrics."""
from common import *
from combine import indices
items=[];comparisons=[];cross=[];check=[]
for ch in [20,7]:
    d=pd.read_csv('F'+str(ch)+'_selected.csv')
    for i in range(1,6):
        sel=indices(i)
        spec,src=read(root/f'F{ch}_{i}')
        prior,earlier=read(root/f'E_{i}')
        old,base=ref(ch,i)
        v=old['v'];idx=old['idx'];g=groups[idx];ix=boot(g)
        for key in sel:
            for j in range(4):
                p=src[f'{j}_{key}']
                assert p.shape==(10,42)
                if ch==20:assert np.array_equal(p[:5],earlier[f'{j}_{key}@{sel[key]}'])
        for name in d.family.unique():
            if name in base:arr=base[name]
            else:arr=np.concatenate([src[f'{j}_{name}'] for j in range(4)],axis=1)
            q=arr.mean(0)
            for cohort in ['pd_eeg','iowa']:
                use=g==cohort
                items.append(dict(ch=ch,dev=i,model=name,cohort=cohort,**metrics(v[use],q[use],g[use],y[idx][use])))
            if ch==7:
                src20=np.load(root/f'F20_{i}'/'data.npz')
                old20,base20=ref(20,i)
                assert np.array_equal(idx,old20['idx']) and np.allclose(v,old20['v'])
                a=base20[name] if name in base20 else np.concatenate([src20[f'{j}_{name}'] for j in range(4)],axis=1)
                cross.append(dict(dev=i,model=name,**effect(v,q,a.mean(0),ix)))
    avg=d.groupby('family').mean(numeric_only=True)
    e=avg.loc['Expert']
    for name,row in avg.iterrows():
        sub=d[d.family==name]
        gain=e.mae-row.mae;wins=int((sub.gain>1e-8).sum())
        eligible=bool(gain>=.02 and wins>=4 and max(row.pd-e.pd,row.iowa-e.iowa)<=.05 and row.wrong-e.wrong<=.02 and e.balanced-row.balanced<=.02)
        comparisons.append(dict(ch=ch,family=name,mae=row.mae,gain=gain,wins=wins,eligible=eligible,
            positive_ci=int((sub.lo>0).sum()),seed_sd=row.seed_sd,fold_sd=row.fold_sd))
for name,data in [('channels',cross),('cohorts',items),('eligibility',comparisons)]:
    pd.DataFrame(data).to_csv(name+'.csv',index=False,float_format='%.8g')
valid=[v for v in comparisons if v['eligible'] and v['ch']==20]
lock=dict(ch=20,primary=min(valid,key=lambda k:k['mae'])['family'] if valid else 'Expert',
          settings=[indices(i) for i in range(1,6)],config_hash=sha('E_selected.csv'))
Path('decision.json').write_text(json.dumps(lock,indent=2))
print(lock)
