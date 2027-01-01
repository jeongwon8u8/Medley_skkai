"""Phase 5 kernel library. Train-only scaling and kernel normalization."""
from p4_run import *
from p4_repr import regions
from scipy.optimize import nnls
from scipy.sparse.linalg import lsqr
from sklearn.metrics.pairwise import rbf_kernel
from scipy.special import softmax
def gram(x):return x@x.T/x.shape[1]
def scale(e,u=1.3,d=1.):return np.where(e>0,u*e,d*e)
def solve(K,r,alpha=3,w=None):
    n=len(r);A=K[:n,:n]+np.diag(alpha/np.maximum(w,1e-5)) if w is not None else K[:n,:n]+np.eye(n)*alpha
    b=np.linalg.solve(A,r)
    return K[:,:n]@b
def robust(K,r,mode,alpha=3):
    n=len(r);p=solve(K,r,alpha)
    for _ in range(30):
        err=r-p[:n];size=np.sqrt(err**2+.01)
        if mode.startswith('huber'):w=np.minimum(1,float(mode[5:])/size)
        elif mode=='irls':w=1/(1+(err/3)**2)
        elif mode=='asym':w=np.where(err<0,1.3,.8)
        else:
            tau=float(mode);w=np.where(err>=0,tau,1-tau)*2/size
        q=solve(K,r,alpha,w)
        if np.max(abs(p-q))<1e-6:return q[n:]
        p=q
    return p[n:]
def sources():
    global extra
    from p4_repr import prepare
    _,links=prepare()
    extra={'connect':np.column_stack(list(links.values()))}
    layers=[read(private/f'layer{i}')[1] for i in range(210)]
    for k in ['early','middle','late']:extra[k]=np.stack([d[k] for d in layers]).astype(float)
    x,_=features(20)
    extra['region']=np.column_stack([x.reshape(210,20,128)[:,g].mean(1) for g in regions])
def blocks(f):
    return dict(last=gram(f.x),spec=gram(f.z),anchor=gram(f.anc),clinical=gram(f.c),
        **{k:gram(std(v[f.u],f.n)) for k,v in extra.items()})
def mk(f,B):
    n=f.n;keys=list(B);arr=np.stack(list(B.values()))
    V=arr[:,:n,:n].reshape(len(keys),-1).T
    V=V/np.linalg.norm(V,axis=0).clip(1e-10)
    w=nnls(V,np.outer(f.r,f.r).ravel())[0];w/=max(w.sum(),1e-10)
    return np.einsum('i,ijk->jk',w,arr),dict(zip(keys,w))
def kernel(f,path):
    n=f.n;r=f.r;B=blocks(f);e=old(f);out={};meta={}
    L=B['last'];c=np.c_[f.anc,f.c];C=gram(c);K=L+256*C
    base=solve(K,r)[n:]
    _,locked=read(private/f'P4L20_{f.i}_{f.j}')
    assert np.allclose(locked['fixed10'],.7*scale(e)+.3*base)
    out['phase4']=locked['fixed10']
    def add(k,M=None,p=None,alpha=3):
        if p is None:p=solve(M,r,alpha)[n:]
        out[k]=.7*scale(e)+.3*p
        pred[k]=p
    pred={'phase4':base}
    for name,metric in [('trace',np.trace),('fro',np.linalg.norm)]:
        a,b=[metric(z[:n,:n]) for z in [L,C]]
        meta[name]=[float(a),float(b)]
        for w in [1,16,256]:add(name+str(w),L+w*a/b*C)
    for w in [2,8,32,128,512,1024,4096]:add('clinical'+str(w),L+w*C)
    for j,key in enumerate(['anchor','age','sex','motor','missing']):
        M=np.outer(c[:,j],c[:,j])*256/5
        for mult in [0,.1,10]:add(key+str(mult),K+(mult-1)*M)
    for key,v in B.items():add('single_'+key,v)
    A,meta['weights']=mk(f,B)
    add('nnls',A);add('uniform',sum(B.values())/len(B))
    add('top2',sum(B[k] for k in sorted(B,key=meta['weights'].get,reverse=True)[:2])/2)
    add('rbf',rbf_kernel(f.x,gamma=.5/f.x.shape[1])+256*C)
    add('poly',(1+L)**2+256*C)
    for key,M in [('spec',B['spec']),('reg',B['region']),('interaction',L*C),('global',L),('connect',B['connect']),('learn',A)]:
        for w in [.1,1,5]:add('group_'+key+str(w),K+w*M)
    for mode in ['huber1','huber2','huber4','0.5','0.4','0.6','asym','irls']:
        add('robust_'+mode,p=robust(K,r,mode))
    add('magnitude',p=solve(K,r,3,np.clip(abs(r)/2,.25,2))[n:])
    # Explicit primal least squares independent of the dual solve. No intercept.
    D=np.c_[f.x/np.sqrt(f.x.shape[1]),c*np.sqrt(256/5)]
    beta=lsqr(D[:n],r,damp=np.sqrt(3),atol=1e-13,btol=1e-13,iter_lim=800)[0]
    meta['primal_delta']=abs(D[n:]@beta-base).max()
    assert meta['primal_delta']<1e-7
    np.savez(path/'kernel.npz',**pred)
    return out,meta
if __name__=='__main__':
    sources();run('P5K',kernel,['p5_kernel.py'])
