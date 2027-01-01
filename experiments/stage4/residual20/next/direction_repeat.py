"""Across-development recurrence. No individual rows leave memory."""
from common import *
rows=[]
for i in range(1,6):
    d,a=ref(20,i);r=d['v'];q=a['Expert']
    _,p=read(root/f'G_{i}')
    votes=[np.concatenate([p[f'{j}_{k[2:]}'] for j in range(4)],1).mean(0) for k in p.files if k.startswith('0_diag_') and 'majority' not in k]
    hit=(np.array(votes+[v.mean(0) for v in a.values()])*r>0).mean(0)
    rows.append(pd.DataFrame(dict(idx=d['idx'],hard=hit<=.2,wrong=q.mean(0)*r<0,
        seed_wrong=(q*r<0).mean(0),down=r<0,error=abs(r-q.mean(0)),clinical=abs(r))))
m=pd.concat(rows).groupby('idx')
assert len(m)==210 and m.size().eq(4).all()
z=m.mean()
z['unstable']=z.down.between(.01,.99)
z['pd']=(groups[z.index]=='pd_eeg').astype(float)
z['frequency']=np.select([z.hard==0,z.hard<=.5],['never','one_two'],default='three_four')
out=z.groupby('frequency').mean()
out['patients']=z.groupby('frequency').size()
assert out.patients.min()>=10
out.to_csv('direction_repeat.csv',float_format='%.7g')
print(out.round(3).to_string())
