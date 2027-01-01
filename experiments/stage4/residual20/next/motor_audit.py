"""Paired source-only transfer sensitivity, no refitting or selection."""
from common import *

def compare(source):
    full,masked=[read(root/f'transfer_{source}_{j}')[1] for j in (0,1)]
    b=full['idx']
    assert np.array_equal(b,masked['idx']) and np.all(groups[b]!=source)
    ix=boot(groups[b])
    for k in ['Clinical','EEG','Direct','Ridge','Expert','Joint','consensus']:
        def pred(d):
            q=d[k] if k in d.files else np.mean([d[f'{i}_{k}'] for i in range(1,6)],axis=(0,1))
            return d['base']+q
        a,c=pred(full),pred(masked)
        if k=='EEG':
            assert np.allclose(a,c)
            c=a
        yield dict(source=source,target=groups[b][0],family=k,n=len(b),
                   full=abs(y[b]-a).mean(),masked=abs(y[b]-c).mean(),**effect(y[b],c,a,ix))

if __name__=='__main__':
    pd.DataFrame([r for s in ('iowa','pd_eeg') for r in compare(s)]).to_csv('motor.csv',index=False,float_format='%.7g')
