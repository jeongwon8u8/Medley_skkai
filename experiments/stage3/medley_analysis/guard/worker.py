"""One deterministic CPU fold, data supplied only via private staging."""
import sys
import os
import time
import numpy as np

def run(path,fold):
    start=time.monotonic()
    data=np.load(path,allow_pickle=False)
    assert set(data.files)=={'X','S','y','B','role'}
    x,s,y,b=[data[k].astype(float) for k in ('X','S','y','B')]
    assert x.shape==(210,2560) and s.shape==(210,20,12)
    t,v,h=[np.where(data['role'][fold]==j)[0] for j in range(3)]
    assert (len(t),len(v),len(h))==(134,34,42)
    b=b[fold]
    rng=np.random.default_rng(7+fold)
    def std(z):
        scale=z[t].std(0)
        return (z-z[t].mean(0))/np.where(scale>0,scale,1)
    X=std(x)
    S=std(s.reshape(210,-1))
    r=y-b
    out={'index':h,'clinical':b[h]}
    def fit(z,target):
        A=z[t]
        l,u=np.linalg.eigh(A@A.T)
        l=np.maximum(l,0)
        m=target[t].mean(0)
        q=target[t]-m
        aa=np.logspace(-1,5,13)
        co=u@((u.T@q)[:,None]/(l[:,None]+aa))
        val=z[v]@A.T@co+m
        k=np.abs(val-target[v,None]).mean(0).argmin()
        return A.T@co[:,k],m,aa[k],1+sum(l/(l+aa[k]))
    def predict(name,z,target,base):
        w,m,alpha,df=fit(z,target)
        out[name]=base+z[h]@w+m
        out['hp_'+name]=[alpha,df]
        return w,m
    w,m=predict('residual',X,r,b[h])
    predict('lead',X,y,0)
    predict('spectral',S,y,0)
    predict('spectral_res',S,r,b[h])
    predict('both',np.c_[X,S],r,b[h])
    out['mean']=b[h]+m
    out['shuffle']=[]
    for _ in range(20):
        z=X.copy()
        z[t]=z[rng.permutation(t)]
        ww,mm,_,_=fit(z,r)
        out['shuffle'].append(b[h]+z[h]@ww+mm)
    U,d,V=np.linalg.svd(X[t],full_matrices=False)
    pc=X@V[:32].T
    out['pc_effect']=np.stack([pc[h,:8]@(V[:8]@w),pc[h,8:]@(V[8:32]@w),
                               X[h]@w-pc[h]@(V[:32]@w)])
    for name,z in [('lead',X),('spectral',S),('both',np.c_[X,S])]:
        basis=np.linalg.svd(z[t],full_matrices=False)[2][:32]
        predict('p32_'+name,std(z@basis.T),r,b[h])
    for j in range(20):
        sl=slice(128*j,128*(j+1))
        predict('drop'+str(j),np.delete(X,sl,axis=1),r,b[h])
        val=X[h,sl]@w[sl]
        out['effect'+str(j)]=val
        out['norm'+str(j)]=np.linalg.norm(w[sl])
        out['perm'+str(j)]=[out['residual']-val+rng.permutation(val) for _ in range(20)]
    target=s.mean(1)
    def probe(name,z):
        # Train-only least squares and separately tuned ridge per spectral target.
        mu=target[t].mean(0)
        beta=np.linalg.lstsq(z[t],target[t]-mu,rcond=1e-10)[0]
        out['ols_'+name]=z[h]@beta+mu
        out['ridge_'+name]=np.stack([z[h]@fit(z,target[:,j])[0]+mu[j] for j in range(12)],1)
    out['mean_probe']=np.tile(target[t].mean(0),(len(h),1))
    probe('full',X)
    probe('pc32',std(pc))
    probe('random',std(rng.normal(size=X.shape)))
    for j in range(20):
        probe('ch'+str(j),X[:,j*128:(j+1)*128])
    out['seconds']=time.monotonic()-start
    assert all(np.isfinite(value).all() for value in out.values())
    return out

if __name__=='__main__':
    out=run(sys.argv[1],int(sys.argv[2]))
    np.savez_compressed('pending.npz',**out)
    os.replace('pending.npz','result.npz')
    print('DONE',round(out['seconds'],3))
