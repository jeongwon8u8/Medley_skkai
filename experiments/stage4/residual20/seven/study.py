"""Local development, 7 channels only. Requires the verified inner01 archive."""
import sys,json,time,hashlib,zipfile,os
from pathlib import Path
import numpy as np
from scipy.special import expit
from scipy.optimize import minimize
from sklearn.linear_model import ElasticNet
sys.path.insert(0,str(Path(__file__).resolve().parents[3]/"stage3/medley_analysis/guard"))
from baseline import P,load,rows,grid
X,ids,y,folds=load(7)
private=P/'res07'
private.mkdir(exist_ok=True)
rest=P/'analysis01/restored01'
assert hashlib.sha256((rest/'transfer.npz').read_bytes()).hexdigest()=='ce03c804e79390817be79580bd4563db4ce6e4fc2fe22e77507f763796da6304'
with zipfile.ZipFile(rest/'resume_verified01.zip') as z:
    import io
    ix=np.load(io.BytesIO(z.read('local_order.npy'))).argsort()
data=np.load(rest/'transfer.npz')
X20,ids20,y20,ff=load(20)
assert ids==ids20 and np.array_equal(y,y20) and np.array_equal(X20,data['X'][ix])
assert all(np.array_equal(a,b) for aa,bb in zip(folds,ff) for a,b in zip(aa,bb))
with zipfile.ZipFile(P/'LEAD_features_comparison_private.zip') as source:
    meta=json.loads(source.read('FEATURE_MANIFEST.json'))['files']
    def channels(tag):return meta['fast_features/v3/lead_'+tag+'/features_all.npz']['channels']
    positions=[channels('common_20').index(k) for k in channels('leapd_7')]
assert X.shape==(210,896) and len(set(positions))==7
S=data['S'][ix][:,positions].copy()
S[:,:,:10]=np.log(np.maximum(S[:,:,:10],1e-12))
archive=zipfile.ZipFile(P/'AB_v3_results_private.zip')
gmap={r['subject_uid']:r['cohort'] for r in rows(archive.read('reproduction/aligned/team_v3_20ch.csv'))}
groups=np.array([gmap[u] for u in ids])
def cache(stage,i,j):
    return np.load(P/stage.replace('01','07')/f'o{i}_i{j}.npz',allow_pickle=False)

def std(x,n):
    sd=x[:n].std(0)
    return (x-x[:n].mean(0))/np.where(sd>1e-9,sd,1.)

class Split:
    def __init__(self,i,j):
        self.i=i;self.j=j
        f=cache('inner01',i,j)
        self.a,self.b,self.r,self.v=[f[k] for k in ('a','idx','r','v')]
        self.m=f['m'][:,10]
        self.mv=f['R1'][:,10]
        self.n=n=len(self.a)
        self.idx=np.r_[self.a,self.b]
        assert n==126 and len(self.b)==42 and len(set(self.idx))==168
        assert not set(self.idx)&set(folds[i-1][2])
        self.x=std(X[self.idx],n)
        self.s=std(S[self.idx].reshape(168,-1),n)
        self.z=std(S[self.idx].mean(1),n)
        self.anchor=y[self.idx]-np.r_[self.r,self.v]
        self.scale=max(.1,1.4826*np.median(abs(self.r-np.median(self.r))))
        self.U,self.sv,V=np.linalg.svd(self.x[:n],full_matrices=False)
        self.pc=self.x@V.T
        self.pc0=std(self.pc[:,:64],n)

def first(f):
    a,b,r,v,n=f.a,f.b,f.r,f.v,f.n
    inner=cache('inner01',f.i,f.j)
    prior=cache('refine01',f.i,f.j)
    net=cache('neural01',f.i,f.j)
    for d in [prior,net]:
        assert np.array_equal(d['idx'],b) and np.allclose(d['v'],v)
    out={k:inner[k] for k in ['R1','W0','MAE','L1','Huber']}
    out.update({k:prior[k] for k in ['R56','H56','HY0','N0']})
    out['N48']=net['N48']
    out['A3_56']=inner['A3'][:,np.linspace(0,152,56,dtype=int)]
    out['A3_all']=inner['A3']
    conf={k:'cached grid, zero-based column' for k in out}
    al=np.logspace(3,6,8)
    def group(name,blocks):
        out[name]=np.column_stack([grid(t[:n],r,t[n:],al) for t in blocks])
        conf[name]=dict(alpha=al.tolist(),order='block then alpha',blocks=len(blocks))
    t=f.x.reshape(168,7,128)
    blocks=[f.x]
    for ch in [[6],[0,3,4,5],[1,2]]:
        for factor in [.25,4]:
            w=np.ones(7);w[ch]=np.sqrt(factor)
            blocks.append((t*w[None,:,None]).reshape(168,-1))
    group('region',blocks)
    spec=f.s*np.sqrt(896/84)
    ratio=f.z*np.sqrt(896/12)
    group('spec',[spec]+[np.c_[f.x,q*w] for q in [spec,ratio] for w in [.25,.5,1.]])
    group('scale',[f.x]*1)
    out['scale']=np.column_stack([out['scale']*w for w in [.25,.5,.75,.9,1,1.1,1.25]])
    conf['scale']['multipliers']=[.25,.5,.75,.9,1,1.1,1.25]
    vals=[];cfg=[]
    for rank in (16,32):
        for mix in [.05,.25,.5,.9]:
            for penalty in np.geomspace(.02,1.5,7):
                fit=ElasticNet(alpha=penalty,l1_ratio=mix,max_iter=5000,tol=1e-7).fit(f.pc0[:n,:rank],r)
                vals.append(fit.predict(f.pc0[n:,:rank]));cfg.append([rank,mix,penalty])
    out['EN']=np.array(vals).T;conf['EN']=cfg
    # smooth hinge on extra harm; confidence-weighted sign penalty
    F=f.pc[:n];G=f.pc[n:];sc=f.scale
    vals=[];cfg=[]
    for harm,direction in [(0,0),(.25,0),(.75,0),(1.5,0),(0,.1),(0,.3),(.5,.2)]:
        for alpha in al:
            def fun(u):
                p=F@u[:-1]+u[-1]
                e=p-r
                h=np.clip(e,-sc,sc)
                loss=e*h-.5*h*h
                ab=np.sqrt(e*e+1e-6);z=ab-abs(r)-.1*sc
                l=np.sqrt(z*z+1e-6)
                loss+=.5*harm*sc*(z+l)
                h+=.5*harm*sc*(1+z/l)*e/ab
                weight=direction*np.minimum(abs(r)/sc,1)
                sign=np.sign(r)
                loss+=weight*sc**2*np.logaddexp(0,-sign*p/sc)
                h-=weight*sc*sign*expit(-sign*p/sc)
                return loss.sum()+.5*alpha*u[:-1]@u[:-1],np.r_[F.T@h+alpha*u[:-1],h.sum()]
            fit=minimize(fun,np.r_[np.zeros(F.shape[1]),np.median(r)],method='L-BFGS-B',jac=True,options={'maxiter':1000})
            assert fit.success
            vals.append(G@fit.x[:-1]+fit.x[-1]);cfg.append([harm,direction,alpha])
    out['harm_sign']=np.array(vals).T;conf['harm_sign']=cfg
    return out,conf

def write(stage,i,fn,source,settings):
    file=private/f'{stage}_{i}.npz'
    sig=hashlib.sha256(Path(source).read_bytes()+Path(__file__).read_bytes()+json.dumps(settings,sort_keys=True).encode()).hexdigest()
    if file.exists():
        with np.load(file) as old:
            assert old['signature'].item()==sig
            print('verified skip',file.name,flush=True)
        return
    t0=time.monotonic()
    out={'signature':sig,'settings':json.dumps(settings)}
    for j in range(4):
        f=Split(i,j)
        pred,conf=fn(f)
        assert all(np.isfinite(q).all() for q in pred.values())
        out.update({f'{j}_{key}':q for key,q in pred.items()})
        out[f'{j}_idx']=f.b;out[f'{j}_v']=f.v
        out[f'{j}_config']=json.dumps(conf)
        out[f'{j}_ratio']=f.z[f.n:,8]
    assert len(set(np.concatenate([out[f'{j}_idx'] for j in range(4)])))==168
    out['seconds']=time.monotonic()-t0
    out['status']='Completed'
    tmp=file.with_suffix('.pending.npz')
    np.savez_compressed(tmp,**out)
    os.replace(tmp,file)
    print(stage,i,round(out['seconds'],2),flush=True)
if __name__=='__main__':
    for i in range(1,6):
        write('L07',i,first,__file__,dict(version=1,channels=7))

