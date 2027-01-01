"""Recalculate per-development scores, verify private hashes and publish aggregate frontiers."""
from p4_run import *
stages='P22_23 P24_25 P25_27 P28 P30_32 P4E P4F20 P4F7 P4G P4K P4R P4L20 P4L7 P4C'.split()
tables=[];checks=[]
for s in stages:
    ch=7 if s in ['P4L7','P4F7'] else 20
    table=pd.read_csv(s+'_details.csv')
    files=0;secs=0
    for i in range(1,6):
        d,a=ref(ch,i);z=[]
        for j in range(4):
            m,v=read(private/f'{s}_{i}_{j}');files+=len(m['hashes']);secs+=m['seconds'];z.append(v)
        idx=np.concatenate([v['idx'] for v in z])
        assert np.array_equal(idx,d['idx']) and len(set(idx))==168 and not set(idx)&set(folds[i-1][2])
        for row in table[table.dev==i].itertuples():
            q=a['Expert'] if row.key=='Expert' else np.concatenate([v[row.key] for v in z],axis=1)
            assert len(q)==row.seeds
            for field,value in metrics(d['v'],q.mean(0),groups[idx],y[idx]).items():
                assert abs(getattr(row,field)-value)<1e-6
    t=pd.read_csv(s+'_summary.csv')
    np.testing.assert_allclose(t.mae,table.groupby('key').mae.mean()[t.key],atol=1e-6)
    checks.append(dict(stage=s,channels=ch,files=files,seconds=secs,arms=len(t)-1))
    if s in ['P24_25','P25_27']:t=t[~t.key.isin(['clinical','mix_clinical'])]
    tables.append(t.assign(stage=s,ch=ch))
allrows=pd.concat(tables,ignore_index=True)
pareto=[]
for (ch,count),df in allrows.groupby(['ch','seeds']):
    df=df.sort_values(['mae','direction'],ascending=[True,False]).drop_duplicates(['mae','direction'])
    pareto.append(df[df.direction>df.direction.cummax().shift(fill_value=-1)])
pd.concat(pareto).to_csv('phase4_pareto.csv',index=False)
pd.DataFrame(checks).to_csv('phase4_checks.csv',index=False)
print(pd.DataFrame(checks).sum(numeric_only=True))
print(max(read(private/f'layer{i}')[0]['delta'] for i in range(210)))
print(pd.concat(pareto).query('ch==20 and seeds==10')[['stage','key','mae','direction']].to_string(index=False))
