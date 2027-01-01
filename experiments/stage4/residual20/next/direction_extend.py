"""Extend P17 without repeating the three seeds. Test fixed mixtures only."""
from direction_train import *
import shutil

def extend(f,path,settings):
    i,j=f.i,f.j
    def get(stage,k):
        return read(root/f'{stage}_{i}')[1][f'{j}_{k}']
    dst=path/f'votes{j}.npz';src=root/f'H_{i}'/dst.name
    if not dst.exists():shutil.copyfile(src,dst)
    assert sha(src)==sha(dst)
    new,_=train(f,path,settings)
    h=np.concatenate([get('H','P17_focal'),new['P17_focal']])
    assert h.shape==(10,42)
    g=get('G','P18_log1');gate=get('I','P20_gentle0.1')
    e=prior(f)
    out={'focal5':h[:5],'focal10':h}
    for k,v in [('projection',g),('specialist',h),('gate',gate),('both',.5*(h+g))]:
        for w in [.1,.25,.5]:
            out[k+str(w)]=(1-w)*e+w*v
    return out,{k:dict(recipe=k,seeds=len(v)) for k,v in out.items()}
if __name__=='__main__':
    execute('J',extend,dict(arms=['P17_focal'],seeds=list(range(37,100,10))),dependencies=['direction_extend.py','direction_train.py','direction_screen.py'])
