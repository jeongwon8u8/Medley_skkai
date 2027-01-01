"""Verify completed stages and select one candidate per stage by the registered score."""
from common import *
def audit(stages):
    checks=[];choices={}
    for stage in stages:
        table=pd.read_csv(stage+'_trials.csv')
        for i in range(1,6):
            folder=root/f'{stage}_{i}'
            meta,d=read(folder)
            assert meta['status']=='Completed'
            prior,_=ref(20,i)
            ix=np.concatenate([d[f'{j}_idx'] for j in range(4)])
            assert np.array_equal(ix,prior['idx']) and len(np.unique(ix))==168
            assert not set(ix)&set(folds[i-1][2])
            files=len(meta['hashes']);nested=0
            if stage=='I':
                for j in range(4):
                    seen=[]
                    for h in range(4):
                        m,b=read(folder/f'nested{j}_{h}')
                        assert m['status']=='Completed' and m['sig']==sha('direction_gate.py')
                        seen.extend(b['idx']);files+=len(m['hashes']);nested+=1
                    assert sorted(seen)==sorted(cache('inner01',i,j)['a'])
            sub=table.query('dev==@i')
            for key in d.files:
                if not key.startswith('0_') or key=='0_idx':continue
                k=key[2:]
                q=np.concatenate([d[f'{j}_{k}'] for j in range(4)],1).mean(0)
                row=sub[sub.key==k].iloc[0]
                for field,val in metrics(prior['v'],q,groups[ix],y[ix]).items():
                    np.testing.assert_allclose(row[field],val,atol=1e-6)
            checks.append(dict(stage=stage,dev=i,files=files,nested=nested,seconds=meta['seconds'],verified=True))
        a=pd.read_csv(stage+'_summary.csv')
        a=a[a.family.str.startswith('P')].copy()
        a['score']=a.mae-.5*(a.direction+a.balanced)
        if len(a):choices[stage]=a.sort_values('score').iloc[0].family
    pd.DataFrame(checks).to_csv('direction_checks.csv',index=False)
    print(choices,sum(v['files'] for v in checks))
    return choices
if __name__=='__main__':
    audit(sys.argv[2] if len(sys.argv)>2 else 'GHI')
