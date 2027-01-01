"""Separate sign and size votes, then cross-fit the fusion action for abstention."""
from p6_objective import *
from sklearn.model_selection import KFold
def selective(f,path):
    r,z,e,k,out=inputs(f);n=len(r);u=scale(e,1.15,.8).mean(1)
    def fit(target,lam=200):
        return Ridge(lam).fit(z[:n],target).predict(z[n:])
    def prob(t):
        return LogisticRegression(C=.02).fit(z[:n],t).predict_proba(z[n:])[:,1]
    flip=prob(u[:n]*r<0);pk=prob(k[:n]*r>0)
    dirw=.5*(pk+flip)
    su=np.sign(u[n:]);sk=np.sign(k[n:])
    agree=su==sk
    sign=np.where(dirw>.5,sk,su)
    sizew=fit((abs(abs(k[:n])-abs(r))<abs(abs(u[:n])-abs(r))).astype(float)).clip(0,1)
    mag=(1-sizew)*abs(u[n:])+sizew*abs(k[n:])
    choose=np.where(sizew>.5,abs(k[n:]),abs(u[n:]))
    confidence=np.where(agree,1,2*abs(dirw-.5))
    out.update(separate=sign*mag,chooseMagnitude=sign*np.where(agree,choose,mag),confidence=sign*mag*confidence,
        soft=((1-dirw)*su+dirw*sk)*mag,selectiveSign=sign*mag*(agree|(confidence>.12)))
    ratio=fit(np.clip(abs(r)/(.25+abs(u[:n])),.5,1.5)).clip(.6,1.4)
    out['sizeScale']=ratio*sign*mag
    # Extra split of the OOF meta-training rows to avoid fitted gate scores.
    mix=np.empty(len(k))
    for tr,va in KFold(4,shuffle=True,random_state=83).split(r):
        matrix=np.r_[tr,va]
        zz=std(stack(f)['z'][matrix],len(tr)).clip(-5,5)
        w,_=net(zz,r[tr],u[matrix],k[matrix],configs['mae_0'],7)
        mix[va]=u[va]+w*(k[va]-u[va])
    mix[n:]=read(private/f'P6O_{f.i}_{f.j}')[1]['mae_0'][0]
    actions=np.column_stack([u,k,mix])
    gains=abs(r[:,None])-abs(r[:,None]-actions[:n])
    expected=fit(gains)
    best=expected.argmax(1)
    val=actions[n:]
    out['actionExpert']=val[:,0];out['actionKernel']=val[:,1];out['actionFusion']=val[:,2]
    # Confidence in any benefit vs expected benefit in points.
    confidence=prob(gains[:,2]>0)
    for label,scores,v in [('expected',expected[:,2],val[:,2]),('confidence',confidence-.5,val[:,2]),
                            ('best',expected.max(1),val[np.arange(len(best)),best])]:
        for threshold in [-.2,-.1,-.05,0,.05,.1,.2,.3,.5]:
            out[f'{label}@{threshold}']=np.where(scores>threshold,v,0)
    return out,dict(meta_folds=4,alpha=200)
if __name__=='__main__':run('P6S',selective,['p6_select.py','p6_objective.py'])
