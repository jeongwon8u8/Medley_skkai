"""Calibrate candidate outputs with training-only out-of-fold expert residuals."""
from distribution import *
from anchor import simplex,ridge
from scipy.special import logit
def calibration(f,path):
    z=np.load(root/f'B_{f.i}'/f'base{f.j}.npz')
    n=f.n
    # Fixed-recipe mini-experts re-fitted out of fold; no selected predictions as training labels.
    a=z['pair'][:,0];r=y[f.a]-a[:n];q=z['experts']-a[:,None]
    w=simplex(q[:n],r)
    qe=q[:,2]
    Z=np.c_[np.maximum(qe,0),np.minimum(qe,0)]
    from sklearn.linear_model import LogisticRegression,Ridge
    lin=Ridge(alpha=15).fit(Z[:n],r)
    cls=LogisticRegression(C=.2).fit(qe[:n,None],r>0)
    risk=Ridge(alpha=40).fit(np.c_[Z[:n],abs(qe[:n]),f.c[:n]],np.maximum(abs(r-qe[:n])-abs(r),0))
    return w,lin,cls,risk
def stage(f,path,settings):
    out={};cfg={}
    w,lin,cls,risk=calibration(f,path)
    j=f.j;dev=f.i;n=f.n
    old=ref(20,dev)[1];sl=slice(j*42,(j+1)*42)
    ridgeq,jo,expert=(old[key][:,sl] for key in ['Ridge','Joint','Expert'])
    # Coefficients fitted on honest miniature experts; transfer as an explicit test of portability.
    out['transferStack']=w[0]*ridgeq+w[1]*jo+w[2]*expert
    cfg['transferStack']=dict(parameters=3,weights=w.tolist())
    out['transferScale']=lin.intercept_+np.maximum(expert,0)*lin.coef_[0]+np.minimum(expert,0)*lin.coef_[1]
    cfg['transferScale']=dict(parameters=3,slopes=lin.coef_.tolist(),offset=lin.intercept_)
    post=expit(cls.intercept_[0]+cls.coef_[0,0]*expert)
    out['transferSign']=abs(expert)*(2*post-1)
    cfg['transferSign']=dict(parameters=2,slope=cls.coef_[0,0],offset=cls.intercept_[0])
    for l in [.3,1]:
        z=np.stack([risk.predict(np.c_[np.maximum(v,0),np.minimum(v,0),abs(v),f.c[n:]]) for v in expert])
        key='transferRisk@'+str(l);out[key]=expert*np.exp(-l*np.maximum(z,0))
        cfg[key]=dict(parameters=8,strength=l)
    for j,c in enumerate(settings['profiles']):
        vals,cc=fit(f,path,settings['keys'],c,settings['seeds'])
        for key,v in vals.items():out[key+'@'+str(j)]=v
        for key,v in cc.items():cfg[key+'@'+str(j)]=v
    return out,cfg
if __name__=='__main__':
    execute('D',stage,dict(keys=['refineScale','refineRisk','dual','weightLog'],
        profiles=[profile(8,1,16,heads='partial',ratio=1.5,risk=.1),
                  profile(24,2,32,style='gate',heads='separate',ratio=.7,sign=.5,mag=.25,risk=.15,cos=True),
                  profile(16,2,16,style='res',heads='shared',risk=.05,activation='tanh',lr=.004)],
        seeds=[7,17,27]),dependencies=[__file__,'anchor.py','distribution.py'])
