"""Locked 5 -> 10 seed extension, with identical hyperparameter indices for paired channel checks."""
from search import *
def indices(i):
    table=pd.read_csv('E_selected.csv')
    return {k:int(table[(table.dev==i)&(table.family==k)].iloc[0].key.split('@')[1]) for k in ['weightLog','quantile']}
def learned(f,path,settings,source=None):
    bykey=indices(f.i);keys=['weightLog','quantile']
    out={};cfg={}
    for j in set(bykey.values()):
        c=panel()[j]
        for start in [0,5]:
            seeds=[7+10*i for i in range(start,start+5)]
            if start==0 and source is not None:
                predicted={k:source[f'{f.j}_{k}@{j}'] for k in keys}
                cc={}
            else:
                predicted,cc=fit(f,path,keys,c,seeds,tag='extension'+str(start))
            for key in keys:
                if bykey[key]!=j:continue
                if start==0:out[key]=predicted[key]
                else:
                    out[key]=np.concatenate([out[key],predicted[key]])
                    cfg[key]=dict(cc[key],index=j,seeds=list(range(7,100,10)),channel=settings['ch'])
    return out,cfg
def variants(out,expert,joint):
    a,b=out['weightLog'],out['quantile']
    mid=.5*(a+b)
    # no uncertainty predicted from labels, only model-to-model disagreement
    w=.35/(1+abs(a-b))
    return dict(pair=mid,withJoint=.5*joint+.5*mid,withExpert=.65*expert+.35*mid,
                consensus=expert+w*(mid-expert),pureMedianBlend=.65*expert+.35*b,
                pureLogBlend=.65*expert+.35*a)
def stage(f,path,settings):
    ch=settings['ch']
    src=np.load(root/f'E_{f.i}'/'data.npz') if ch==20 else None
    out,cfg=learned(f,path,settings,src)
    _,base=ref(ch,f.i);sl=slice(42*f.j,42*f.j+42)
    combined=variants(out,base['Expert'][:,sl],base['Joint'][:,sl])
    for k,v in combined.items():
        out[k]=v;cfg[k]=dict(additional_parameters=0,parameters=cfg['weightLog']['parameters']+cfg['quantile']['parameters'],
             note='new neural components only; excludes cached anchor, Joint and Expert; see formula in combine.py')
    return out,cfg
if __name__=='__main__':
    ch=int(sys.argv[2])
    execute('F'+str(ch),stage,dict(ch=ch),ch,dependencies=[__file__,'search.py','distribution.py','E_selected.csv'])
