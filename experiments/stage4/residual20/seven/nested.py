import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[3]/'stage3/medley_analysis/guard'))
"""7ch inner CV only. New C0-like MLP with fixed training recipe."""
from baseline import P,load,rows,grid
import numpy as np,zipfile,torch,json,time
from sklearn.model_selection import StratifiedKFold
from scipy.optimize import minimize
torch.set_num_threads(1)
start=time.monotonic()
X,ids,y,folds=load(7)
out=P/'inner07';out.mkdir(exist_ok=True)
z=zipfile.ZipFile(P/'AB_v3_results_private.zip')
raw={r['subject_uid']:r for r in rows(z.read('reproduction/kit/clinical_raw_210.csv'))}
group={r['subject_uid']:r['cohort'] for r in rows(z.read('reproduction/aligned/team_v3_20ch.csv'))}
g=np.array([group[u] for u in ids])
C=np.array([[float(raw[u][k] or 'nan') for k in ['age','sex','motor','motor_missing']] for u in ids])
assert np.array_equal(np.isnan(C[:,2]),C[:,3].astype(bool))
def split(a):
    for j,k in StratifiedKFold(4,shuffle=True,random_state=42).split(a,g[a]):
        yield a[j],a[k]
def features(a,b):
    def make(ix):
        c=C[ix].copy()
        c[:,0]=(c[:,0]-C[a,0].mean())/C[a,0].std()
        for key in np.unique(g[a]):
            v=C[a[g[a]==key],2]
            mask=g[ix]==key
            c[mask,2]=np.nan_to_num((c[mask,2]-np.nanmean(v))/np.nanstd(v))
        return c
    return make(a),make(b)
cache={}
def clinical(a,b):
    key=(tuple(a),tuple(b))
    if key in cache:return cache[key]
    A,B=features(a,b)
    torch.manual_seed(7)
    params=[]
    for m,n in [(4,16),(16,8),(8,1)]:
        for shape in [(10,m,n),(10,1,n)]:
            params.append(torch.nn.Parameter(torch.empty(shape).uniform_(-m**-.5,m**-.5)))
    def net(x):
        w,b,u,c,v,d=params
        return ((torch.nn.functional.gelu(x@w+b)@u+c)@v+d).squeeze(-1)
    xx=torch.tensor(A,dtype=torch.float32)
    yy=torch.tensor(y[a]-y[a].mean(),dtype=torch.float32)
    opt=torch.optim.AdamW(params,lr=.01,weight_decay=.01)
    for epoch in range(80):
        opt.zero_grad()
        ((net(xx)-yy)**2).mean(1).sum().backward()
        opt.step()
    with torch.no_grad():
        pred=net(torch.tensor(B,dtype=torch.float32)).numpy()+y[a].mean()
    cache[key]=pred
    return pred
def residuals(a):
    r=np.full(len(y),np.nan)
    for j,k in split(a):r[k]=y[k]-clinical(j,k).mean(0)
    return r[a]
def std(a,b):
    x=X[a];sd=x.std(0);sd[sd==0]=1
    return (x-x.mean(0))/sd,(X[b]-x.mean(0))/sd
A=np.logspace(-1,7,17)
def robust(F,G,r,lam,kind):
    scale=max(.1,1.4826*np.median(abs(r-np.median(r))))
    def fn(u):
        e=F@u[:-1]+u[-1]-r
        if kind=='Huber':
            h=np.clip(e,-scale,scale)
            loss=e*h-.5*h*h
        else:
            ab=np.sqrt(e*e+1e-6)
            extra=ab-abs(r)-.25*scale
            hinge=np.sqrt(extra**2+1e-6)
            w=.3 if kind=='L1' else 0
            loss=scale*(ab+w*.5*(extra+hinge))
            h=scale*e/ab*(1+w*.5*(1+extra/hinge))
        return loss.sum()+.5*lam*u[:-1]@u[:-1],np.r_[F.T@h+lam*u[:-1],h.sum()]
    opt=minimize(fn,np.r_[np.zeros(F.shape[1]),np.median(r)],jac=True,method='L-BFGS-B',options={'maxiter':3000,'maxcor':40})
    assert opt.success
    return G@opt.x[:-1]+opt.x[-1]
summary=[]
for outer,(train,val,_) in enumerate(folds,1):
    cache.clear()
    pool=np.sort(np.r_[train,val])
    records=[]
    for inner,(a,b) in enumerate(split(pool)):
        r=residuals(a);cl=clinical(a,b)
        v=y[b]-cl.mean(0)
        old=np.load(P/'inner01'/f'o{outer}_i{inner}.npz')
        assert np.array_equal(old['idx'],b) and np.array_equal(old['a'],a) and np.allclose(old['v'],v) and np.allclose(old['r'],r)
        r,v=old['r'],old['v']
        x,q=std(a,b)
        U,s,V=np.linalg.svd(x,full_matrices=False)
        F=U*s;G=q@V.T
        preds={'R1':grid(x,r,q,A),'clinical':np.zeros((len(b),1))}
        ca,cb=features(a,b)
        preds['C1']=grid(ca-ca.mean(0),y[a],cb-ca.mean(0),A[:13])-cl.mean(0)[:,None]
        m=np.zeros((len(y),len(A)))
        for j,k in split(a):
            xx,zz=std(j,k)
            m[k]=grid(xx,residuals(j),zz,A)
        d=abs(m[a])
        order=np.argsort(r[:,None]/np.where(d>0,m[a],1),axis=0)
        cum=np.take_along_axis(d,order,axis=0).cumsum(0)
        ix=order[(cum>=cum[-1]/2).argmax(0),np.arange(len(A))]
        w=np.clip(r[ix]/m[a][ix,np.arange(len(A))],0,1.25)
        preds['W0']=preds['R1']*w
        preds['A3']=np.column_stack([G@(s/(s**2+alpha*np.r_[np.ones(8),np.full(24,mid),np.full(len(s)-32,tail)])*(U.T@(r-r.mean())))+r.mean() for alpha in A for mid in (1,1/3,3) for tail in (1,1/3,3)])
        for kind in ['Huber','MAE','L1']:
            preds[kind]=np.column_stack([robust(F,G,r,alpha,kind) for alpha in A[8:]])
        np.savez(out/f'o{outer}_i{inner}.npz',**preds,idx=b,v=v,w=w,m=m[a],r=r,spread=cl.std(0),a=a)
        records.append((b,v,preds))
    result={}
    for name in preds:
        err=np.stack([abs(v[:,None]-p[name]).mean(0) for b,v,p in records])
        best=int(err.mean(0).argmin())
        result[name]=[best,float(err.mean(0)[best]),err[:,best].tolist()]
    summary.append(result)
    (out/'summary.json').write_text(json.dumps(summary))
    print(outer,round(time.monotonic()-start,2),flush=True)
for name in summary[0]:
    print(name,np.mean([r[name][1] for r in summary]))

