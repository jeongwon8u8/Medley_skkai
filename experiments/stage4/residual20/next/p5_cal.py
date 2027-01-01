"""Anchor calibration. Retrain the full frozen-recipe heads for each changed anchor."""
from p5_kernel import *
from transfer_controls import original
from sklearn.isotonic import IsotonicRegression
from sklearn.model_selection import KFold
from sklearn.kernel_ridge import KernelRidge
def recal(a,b,base,method):
    n=len(a);u=np.r_[a,b];z=base[:,None]
    if method=='linear':return Ridge(8).fit(z[:n],y[a]).predict(z[n:])
    if method=='iso':return IsotonicRegression(out_of_bounds='clip').fit(base[:n],y[a]).predict(base[n:])
    if method=='nonlinear':return base[n:]+KernelRidge(alpha=12,kernel='rbf',gamma=.2).fit(z[:n],y[a]-base[:n]).predict(z[n:])
    c=clinical(a,u,transfer=method=='global')
    if method=='noMotor':c[:,2]=0
    if method=='noMissing':c[:,3]=0
    return Ridge(10).fit(c[:n],y[a]).predict(c[n:])
def calibrated(f,method):
    n=f.n;vec=np.zeros(len(f.u))
    for tr,va in list(KFold(4,shuffle=True,random_state=42).split(f.a))+[(np.arange(n),np.arange(n,len(f.u)))]:
        vec[va]=recal(f.u[tr],f.u[va],f.anchor[np.r_[tr,va]],method)
    return vec
def calibrate(f,path):
    out={};meta={};n=f.n
    for method in ['linear','iso','nonlinear','ensemble','noMotor','noMissing','global']:
        target=calibrated(f,method)
        rho=.25 if method in ['iso','noMotor','noMissing','global','ensemble'] else .5
        new=f.anchor+rho*(target-f.anchor)
        p=path/method;p.mkdir(exist_ok=True)
        if not (p/'run.json').exists():
            g=build(x,s,f.a,f.b,new,f.i,f.j)
            e,_=original(g,p,f.i)
            k=solve(gram(g.x)+256*gram(np.c_[g.anc,g.c]),g.r)[n:]
            commit(p,dict(e=e,k=k,base=new),dict(sig=sha(__file__)))
        m,d=read(p);assert m['sig']==sha(__file__) and np.allclose(new,d['base'])
        shift=new[n:]-f.anchor[n:]
        out[method]=shift+.7*scale(d['e'])+.3*d['k']
        out[method+'_alone']=shift
        meta[method]=dict(rho=rho,train_bias=(y[f.a]-new[:n]).mean(),old_bias=f.r.mean())
    return out,meta
if __name__=='__main__':
    x,s=features(20)
    run('P5Cal',calibrate,['p5_kernel.py','p5_cal.py','transfer_controls.py','../focus_lock.csv'])
