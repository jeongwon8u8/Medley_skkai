"""Nested predictions for the risk models. Inner validation is never a gate training row."""
from p5_kernel import *
from direction_train import votes,anchors
from sklearn.model_selection import KFold
from sklearn.linear_model import LogisticRegression
def bank(g,e,spread):
    B=blocks(g);n=g.n;L=B['last'];c=np.c_[g.anc,g.c];C=gram(c)
    K=L+256*C;clean=K-256/5*np.outer(c[:,-1],c[:,-1])
    def pred(M):return solve(M,g.r)[n:]
    k=pred(K);group=pred(clean+.1*B['spec']+B['connect'])
    w,_=mk(g,B)
    actions=dict(raw=e.T,up=scale(e).T,kernel=k,light=pred(L+C),heavy=pred(L+4096*C),group=group,
            multi=pred(clean+w),clean=pred(clean),huber=robust(K,g.r,'huber2'),robust=robust(clean,g.r,'huber1'))
    ee=Ridge(1e4).fit(g.x[:n],y[g.a]).predict(g.x[n:])-g.anchor[n:]
    a=np.c_[g.pc[:,:8],g.anc,g.aux]
    pr=LogisticRegression(C=.03).fit(a[:n],g.r<0).predict_proba(a[n:])[:,1]
    neg=g.r<0
    mag=Ridge(50).fit(a[:n][neg],-g.r[neg]).predict(a[n:])
    q=e.mean(0);p=(e>0).mean(0)
    actions.update(down=-pr*np.maximum(0,mag),base=g.anchor[n:],
        z=np.c_[g.c[n:],g.anchor[n:],q,k,abs(q-k),q*k,p,spread,g.aux[n:],ee,np.linalg.norm(g.x[n:],axis=1),e.std(0)])
    return {key:np.atleast_2d(v).reshape(len(q),-1) for key,v in actions.items()}
def stack(f):
    path=private/f'P5stack_{f.i}_{f.j}';path.mkdir(exist_ok=True)
    if not (path/'run.json').exists():
        n=f.n;dest={}
        for h,(tr,va) in enumerate(KFold(4,shuffle=True,random_state=42).split(f.a)):
            _,d=read(root/f'I_{f.i}'/f'nested{f.j}_{h}')
            a,b=f.a[tr],f.a[va];assert np.array_equal(b,d['idx']) and set(a).isdisjoint(b)
            val=anchors(a,b);assert np.allclose(val.mean(0),d['base'])
            g=build(x,s,a,b,np.r_[votes(a).mean(0),d['base']],f.i,f.j)
            for key,v in bank(g,d['q'],val.std(0)).items():
                if key not in dest:dest[key]=np.zeros((len(f.u),v.shape[1]))
                dest[key][va]=v
        for key,v in bank(f,old(f),cache('inner01',f.i,f.j)['spread']).items():dest[key][n:]=v
        commit(path,dest,dict(sig=digest(sha(__file__),sha('p5_kernel.py'))))
    m,d=read(path);assert m['sig']==digest(sha(__file__),sha('p5_kernel.py'))
    return d
if __name__=='__main__':
    sources();x,s=features(20)
    for i in range(1,6):
        for j in range(4):stack(inner(x,s,i,j))
        print(i,flush=True)
