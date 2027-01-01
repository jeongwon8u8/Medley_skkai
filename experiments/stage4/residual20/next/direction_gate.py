"""Nested errors of the frozen Expert recipe. Never fit the gate on in-sample residuals."""
from direction_train import *
from transfer_controls import original

def cascade(f,path,settings):
    n=f.n;u=f.u
    Q=np.empty((10,len(u)));Q[:,n:]=prior(f)
    base=f.anchor.copy();ridge=np.zeros(len(u))
    for h,(tr,va) in enumerate(KFold(4,shuffle=True,random_state=42).split(f.a)):
        p=path/f'nested{f.j}_{h}';p.mkdir(exist_ok=True)
        a,b=u[tr],u[va]
        if not (p/'run.json').exists():
            anchor=np.r_[votes(a).mean(0),anchors(a,b).mean(0)]
            sub=build(x,s,a,b,anchor,f.i,f.j)
            q,_=original(sub,p,f.i)
            commit(p,dict(idx=b,q=q,base=anchor[len(a):],ridge=Ridge(10000).fit(sub.x[:len(a)],sub.r).predict(sub.x[len(a):])),dict(sig=sha(__file__)))
        meta,d=read(p)
        assert np.array_equal(d['idx'],b) and meta['sig']==sha(__file__)
        Q[:,va]=d['q'];base[va]=d['base'];ridge[va]=d['ridge']
    q=Q.mean(0)
    ridge[n:]=Ridge(10000).fit(f.x[:n],f.r).predict(f.x[n:])
    z=std(np.c_[base,q,abs(q),Q.std(0),(Q>0).mean(0),ridge,q-ridge,q*ridge,f.pc[:,:4],f.aux],n)
    r=y[f.a]-base[:n]
    target=q[:n]*r>0
    out={};cfg={}
    for c in [.01,.1]:
        p=LogisticRegression(C=c).fit(z[:n],target).predict_proba(z[n:])[:,1]
        for key,w in dict(shrink=p,reverse=2*p-1,hard=np.where(p<.35,-1,np.where(p<.55,0,1)),
                         gentle=.5+.5*p).items():
            k='P20_'+key+str(c)
            out[k]=(w*q[n:])[None,:];cfg[k]=dict(C=c,rule=key,subfolds=4)
    return out,cfg
if __name__=='__main__':
    x,s=features(20)
    execute('I',cascade,{},dependencies=['direction_gate.py','direction_train.py','transfer_controls.py','../focus_lock.csv'])
