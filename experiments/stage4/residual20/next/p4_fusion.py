from p4_run import *
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.model_selection import KFold
from sklearn.linear_model import LogisticRegression
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.neural_network import MLPRegressor
from scipy.special import softmax
from sklearn.gaussian_process.kernels import RBF,WhiteKernel
def fusion(f,path):
    n=f.n;out={};cfg={};x=f.x;c=np.c_[f.anc,f.c]
    e=old(f).mean(0)
    def kernel(z):return z@z.T/z.shape[1]
    lin=kernel(x);cl=kernel(c);spec=kernel(f.z);prod=lin*cl
    ks=dict(linear=lin,clinical=cl,rbf=rbf_kernel(x,gamma=.5/x.shape[1]),poly=(1+lin)**2,add=lin+cl,product=prod,
            full=lin+cl+prod,spectral=lin+.25*spec)
    alignment=[]
    for v in [lin,cl,prod,spec]:
        a=v[:n,:n];alignment.append(f.r@a@f.r/np.linalg.norm(a))
    ks['mkl']=sum(w*v for w,v in zip(softmax(np.array(alignment)/10),[lin,cl,prod,spec]))
    for k,v in ks.items():
        for lam in [.3,3,30]:
            q=v[n:,:n]@np.linalg.solve(v[:n,:n]+lam*np.eye(n),f.r)
            out['K_'+k+str(lam)]=q
    for length in [4,12]:
        out['GP'+str(length)]=GaussianProcessRegressor(RBF(length)+WhiteKernel(2),optimizer=None).fit(f.pc[:n,:16],f.r).predict(f.pc[n:,:16])
    pred,r,ridge=nested(f);q=pred.mean(1)
    v=np.r_[q,e];t=r-q
    rr=np.r_[ridge,Ridge(1e4).fit(x[:n],f.r).predict(x[n:])]
    # All training-side actions are held out; second-stage inputs use the same nested anchor.
    a=np.r_[y[f.a]-r,f.anchor[n:]]
    z=std(np.c_[a,v,abs(v),rr,v-rr,f.pc[:,:8],f.aux],n)
    for alpha in [30,300,3000]:
        predict=lambda target:Ridge(alpha).fit(z[:n],target).predict(z[n:])
        out['cascade'+str(alpha)]=e+predict(t)
        out['magnitude'+str(alpha)]=np.sign(e)*np.maximum(0,abs(e)+predict(abs(r)-abs(q)))
        pr=LogisticRegression(C=1/alpha).fit(z[:n],q*r<0).predict_proba(z[n:])[:,1]
        out['reverse'+str(alpha)]=np.where(pr>.6,-e,e)
    nets=[MLPRegressor(hidden_layer_sizes=(8,),activation='tanh',max_iter=500,alpha=2,learning_rate_init=.004,
        random_state=s,tol=.0005,n_iter_no_change=15).fit(z[:n],t) for s in (7,17,27)]
    out['neuralCascade']=np.array([e+.25*m.predict(z[n:]) for m in nets])
    cfg['epochs']=[m.n_iter_ for m in nets]
    # Downward-only action trained separately in each nested split.
    down=np.zeros(len(a))
    for tr,va in list(KFold(4,shuffle=True,random_state=42).split(f.a))+[(np.arange(n),np.arange(n,len(a)))]:
        u=f.u[tr];b=f.u[va];m=len(u)
        # Direct MoCA ridge gives an independent downward option against the held-out anchor.
        xx=std(raw[np.r_[u,b]],m)
        down[va]=np.minimum(0,Ridge(2500).fit(xx[:m],y[u]).predict(xx[m:])-a[va])
    d=np.load(root/f'B_{f.i}'/f'base{f.j}.npz')
    actions=np.c_[v*0,v,rr,down,d['pair'][:,1]-a,d['experts'][:,1]-a]
    for alpha in [50,500]:
        risk=abs(actions[:n]-r[:,None])
        pred=Ridge(alpha).fit(z[:n],risk).predict(z[n:])
        out['choose'+str(alpha)]=actions[n:][np.arange(len(e)),pred.argmin(1)]
        for temp in [.1,.5]:
            out[f'action{alpha}_{temp}']=(softmax(-pred/temp,axis=1)*actions[n:]).sum(1)
    cfg.update(kernel_coefficients=n,meta_inputs=z.shape[1],mkl=softmax(np.array(alignment)/10).tolist())
    return out,cfg
if __name__=='__main__':
    raw,_=features(20)
    run('P30_32',fusion,['p4_fusion.py'])
