from p4_diag import *
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
import time
T.set_num_threads(1)
def old(f):
    d,a=ref(20,f.i);sl=slice(42*f.j,42*f.j+42)
    assert np.array_equal(d['idx'][sl],f.b)
    return a['Expert'][:,sl]
def nested(f):
    pred=np.zeros((f.n,10));base=np.zeros(f.n);ridge=base.copy()
    for k in range(4):
        _,d=read(root/f'I_{f.i}'/f'nested{f.j}_{k}')
        ix=[list(f.a).index(u) for u in d['idx']]
        pred[ix]=d['q'].T;base[ix]=d['base'];ridge[ix]=d['ridge']
    assert np.all(base!=0)
    return pred,y[f.a]-base,ridge
def run(stage,fn,deps=(),ch=20):
    x,s=features(ch);h,_,parts=difficult();rows=[];seeds=[];profile=[]
    sig=digest(stage,ch,[sha(k) for k in ['p4_run.py','p4_diag.py',*deps]])
    for i,(idx,r,e) in enumerate(parts,1):
        if ch==7:e=ref(7,i)[1]['Expert'].mean(0)
        data=[];times=[];g=groups[idx];ix=boot(g)
        for j in range(4):
            path=private/f'{stage}_{i}_{j}';path.mkdir(exist_ok=True)
            if not (path/'run.json').exists():
                f=inner(x,s,i,j);start=time.monotonic()
                out,configs=fn(f,path)
                commit(path,dict(idx=f.b,**{k:np.atleast_2d(v) for k,v in out.items()}),dict(sig=sig,seconds=time.monotonic()-start,configs=configs))
            m,z=read(path);assert m['sig']==sig and np.array_equal(z['idx'],idx[j*42:j*42+42])
            data.append(z);times.append(m['seconds'])
            profile.append(dict(dev=i,fold=j,seconds=m['seconds'],files=len(m['hashes']),config=json.dumps(m['configs'])))
        for k in ['Expert',*[key for key in data[0].files if key!='idx']]:
            a=ref(ch,i)[1]['Expert'] if k=='Expert' else np.concatenate([v[k] for v in data],1)
            q=a.mean(0);pred=y[idx]-r+q
            err=abs(r-q);mask=h[idx]&(r<0)
            rows.append(dict(dev=i,key=k,seeds=len(a),**metrics(r,q,g,y[idx]),**effect(r,q,e,ix),
                pearson=np.corrcoef(pred,y[idx])[0,1],spearman=spearmanr(pred,y[idx]).statistic,
                magnitude=abs(abs(q)-abs(r)).mean(),clinical_gain=(abs(r)-err).mean(),hard=err[h[idx]].mean(),
                hard_down=err[mask].mean(),hard_recall=(q[mask]<0).mean(),seed_sd=abs(a-r).mean(1).std(),
                fold_sd=err.reshape(4,42).mean(1).std(),win=int(err.mean()<abs(r-e).mean()-1e-8)))
            for seed,v in enumerate(a):
                for j in range(4):
                    sl=slice(j*42,j*42+42)
                    seeds.append(dict(dev=i,key=k,fold=j,seed=7+seed*10 if len(a)>1 else -1,mae=abs(r-v)[sl].mean(),direction=(r*v>0)[sl].mean()))
        print(stage,i,round(sum(times),1),flush=True)
    d=pd.DataFrame(rows);avg=d.drop(columns=['dev','lo','hi','dz']).groupby('key').mean().sort_values('mae').reset_index()
    for k,v in [('summary',avg),('folds',pd.DataFrame(seeds)),('details',d),('config',pd.DataFrame(profile))]:
        v.to_csv(stage+'_'+k+'.csv',index=False,float_format='%.8g')
    print(avg[['key','mae','direction','balanced','down','hard_down']].head(8).round(4).to_string(index=False))
