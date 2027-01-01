"""Cross-fitted anchors, risk stacking and differences. Inputs never include evaluation labels."""
from common import *
from sklearn.linear_model import Ridge
from sklearn.model_selection import StratifiedKFold
from scipy.optimize import minimize
def folds4(a):
    return list(StratifiedKFold(4,shuffle=True,random_state=42).split(a,groups[a]))
def nn(X,target,mode,seedset,history,name):
    # tanh MLP, vectorized independent seeds. Adam. Save all epoch weights for this small network.
    n=len(target);width=8 if mode=='clinical' else 16
    out=2 if mode=='expert' else 1
    gen=[np.random.default_rng(k) for k in seedset]
    A=np.c_[X,np.ones(len(X))]
    params=[np.stack([g.normal(size=(A.shape[1],width)) for g in gen])/np.sqrt(A.shape[1]),
            np.stack([g.normal(size=(width+1,out)) for g in gen])*.03]
    m=[0.,0.];v=[0.,0.];offset=target.mean() if mode=='clinical' else 0
    t=target-offset
    trace=[]
    for step in range(1,33):
        w,b=params
        hidden=np.tanh(A[:n]@w)
        z=np.concatenate([hidden,np.ones((*hidden.shape[:2],1))],-1)
        o=z@b;logit=o[:,:,0]
        if out==2:
            p=expit(logit);size=np.logaddexp(0,o[:,:,1])
            q=(2*p-1)*size
            grad=np.clip(q-t,-1,1)
            dl=grad*2*p*(1-p)*size+.5*(p-(t>0))
            ds=(grad*(2*p-1)+.2*np.sign(size-abs(t)))*expit(o[:,:,1])
            g=np.stack([dl,ds],-1)
        else:
            q=logit;g=np.clip(q-t,-2,2)[...,None]
        dw=A[:n].T@((g@b[:,:-1].transpose(0,2,1))*(1-hidden**2))
        for k,G in enumerate([dw,z.transpose(0,2,1)@g]):
            G=G/n+.002*params[k]
            m[k]=.9*m[k]+.1*G;v[k]=.999*v[k]+.001*G**2
            params[k]-=.012*(m[k]/(1-.9**step))/(np.sqrt(v[k]/(1-.999**step))+1e-8)
        trace.append(np.concatenate([abs(q-t).mean(1),w.ravel(),b.ravel()]).astype('f'))
    history[name]=np.array(trace)
    o=np.tanh(A[n:]@w)@b[:,:-1]+b[:,None,-1,:]
    return ((2*expit(o[:,:,0])-1)*np.logaddexp(0,o[:,:,1]) if out==2 else o[:,:,0])+offset
def ridge(x,target,lam):
    return Ridge(alpha=lam).fit(x[:len(target)],target).predict(x[len(target):])
def clinical_pred(a,b,transfer=False,drop=False):
    x=clinical(a,np.r_[a,b],drop,transfer)
    return ridge(x,y[a],5)
def rawpair(x,a,b,history,name,seeds,transfer=False,drop=False):
    u=np.r_[a,b];n=len(a)
    xx=std(x[u],n);c=clinical(a,u,drop,transfer)
    cp=np.stack([ridge(c,y[a],k) for k in [1,5,20]])
    ep=np.stack([ridge(xx,y[a],k) for k in [1e3,1e4,1e5]])
    cm=nn(c,y[a],'clinical',seeds,history,name)
    return np.column_stack([cp[1],ep[1],cp.std(0),ep.std(0),cm.mean(0)])
def meta(f,x,s,path,seeds,transfer=False,drop=False):
    # Held-out rows get independent base experts. Each subtraining residual uses subtraining-only clinical OOF.
    cachefile=path/f'base{f.j}.npz'
    if cachefile.exists():
        z=np.load(cachefile);return z['pair'],z['experts']
    h={};a=f.a;n=f.n;pair=np.zeros((len(f.u),5));experts=np.zeros((len(f.u),3))
    for block,(tr,va) in enumerate(folds4(a)+[(np.arange(n),np.arange(n,len(f.u)))]):
        aa=f.u[tr];bb=f.u[va];nt=len(aa)
        pair[va]=rawpair(x,aa,bb,h,'clinical'+str(block),seeds,transfer,drop)
        base=np.zeros(nt+len(bb));base[nt:]=pair[va,0]
        for l,k in folds4(aa):base[k]=clinical_pred(aa[l],aa[k],transfer,drop)
        ff=build(x,s,aa,bb,base,f.i,block,drop,transfer)
        inp=np.c_[ff.pc[:,:16],ff.anc,ff.pc[:,:4]*ff.anc]
        experts[va,0]=base[nt:]+ridge(ff.x,ff.r,1e4)
        experts[va,1]=base[nt:]+nn(np.c_[inp,.5*ff.z],ff.r,'joint',seeds,h,'joint'+str(block)).mean(0)
        experts[va,2]=base[nt:]+nn(inp,ff.r,'expert',seeds,h,'expert'+str(block)).mean(0)
    np.savez(cachefile.with_suffix('.pending.npz'),pair=pair,experts=experts,**h)
    os.replace(cachefile.with_suffix('.pending.npz'),cachefile)
    return pair,experts
def simplex(p,t):
    res=minimize(lambda w:np.mean(np.sqrt((p@w-t)**2+.01)),np.ones(p.shape[1])/p.shape[1],
                 bounds=[(0,1)]*p.shape[1],constraints=dict(type='eq',fun=lambda w:w.sum()-1),method='SLSQP')
    assert res.success
    return res.x
def soft(z):
    a=np.exp(z-z.max(1,keepdims=True));return a/a.sum(1,keepdims=True)
def stage(f,path,settings):
    x,s=features(settings['ch']);seeds=settings['seeds']
    pair,ex=meta(f,x,s,path,seeds)
    n=f.n;t=y[f.a];base=f.anchor
    ca,ea,cs,es,mlp=pair.T
    delta=ea-ca
    info=np.c_[ca,ea,abs(delta),cs,es,f.c]
    out={};config={};hist={}
    def add(key,val,par,**cfg):
        z=np.atleast_2d(val)
        out[key]=z-base[n:]
        config[key]=dict(parameters=par,seeds=seeds if len(z)>1 else [],**cfg)
    def expert(k,anchor,extra=None):
        anc=std(anchor[:,None],n)
        X=np.c_[f.pc[:,:16],anc,f.pc[:,:4]*anc]
        if extra is not None:X=np.c_[X,std(extra,n)]
        q=nn(X,t-anchor[:n],'expert',seeds,hist,k)
        add(k,anchor[n:]+q,(X.shape[1]+1)*16+34,width=16,epochs=32,lr=.012,l2=.002,input=X.shape[1])
    # P6 learns continuous risk on three whole predictions, not an action grid or fixed agreement switch.
    add('P6_equal',ex[n:].mean(1),0)
    w=simplex(ex[:n],t)
    add('P6_global',ex[n:]@w,3,weights=w.tolist())
    z=std(np.c_[info,ex-ex.mean(1,keepdims=True),ex.std(1)],n)
    err=abs(ex[:n]-t[:,None])
    damage=abs(ex[:n]-ca[:n,None])*((ex[:n]-ca[:n,None])*(t-ca[:n])[:,None]<0)
    for lam in [30,150]:
        for risk in [0,.75]:
            pred=ridge(z,err+risk*damage,lam)
            add('P6_risk@'+str((lam,risk)),(ex[n:]*soft(-pred/.35)).sum(1),3*(z.shape[1]+1),penalty=lam,risk=risk)
    # P7 learn mixing from OOF anchors; cross-fit the mixing rule again for correction training.
    A=np.c_[ca,ea];mixed=np.empty((len(base),2))
    for tr,va in folds4(f.a)+[(np.arange(n),np.arange(n,len(base)))]:
        mixed[va,0]=A[va]@simplex(A[tr],t[tr])
        order=np.r_[tr,va];z=std(info[order],len(tr))
        risk=ridge(z,abs(A[tr]-t[tr,None]),100)
        mixed[va,1]=(A[va]*soft(-risk/.5)).sum(1)
    for k,a in [('half',A.mean(1)),('global',mixed[:,0]),('adaptive',mixed[:,1])]:
        add('P7_anchor@'+k,a[n:],dict(half=0,global_=2,adaptive=20).get(k,2))
        expert('P7_'+k,a)
    # P8 separate anchor error from the effect of the identical learned correction.
    recal=np.zeros(len(base))
    for tr,va in folds4(f.a)+[(np.arange(n),np.arange(n,len(base)))]:
        reg=Ridge(alpha=10).fit(base[tr,None],t[tr])
        recal[va]=reg.predict(base[va,None])
    for k,a,count in [('old',base,0),('ridge',ca,5),('mlp',mlp,49),('blend',.5*(base+mlp),50),('recal',recal,2)]:
        add('P8_anchor@'+k,a[n:],count)
        expert('P8_expert@'+k,a)
    for k,extra in [('signed',delta[:,None]),('absolute',abs(delta[:,None])),('polarity',np.sign(delta[:,None])),
                    ('spread',np.c_[cs,es]),('all',np.c_[delta,abs(delta),np.sign(delta),cs,es])]:
        expert('P9@'+k,base,extra)
    np.savez(path/f'history{f.j}.npz',**hist)
    return out,config
if __name__=='__main__':
    execute('B',stage,dict(ch=20,seeds=[7,17,27]),dependencies=[__file__])
