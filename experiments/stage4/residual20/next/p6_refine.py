"""Single bounded comparison. Preserve the three original stochastic fits for each neural objective."""
from p6_objective import *
def refine(f,path):
    r,z,e,k,out=inputs(f);n=f.n;u=scale(e,1.15,.8).mean(1);hist={}
    arm=read(private/f'P6O_{f.i}_{f.j}')[1]
    out['direct']=arm['mae_0'];out['target']=arm['target200_weighted']
    for c,lr,t in [(.1,.01,50),(.5,.01,50),(1.,.01,50),(.3,.003,50),(.3,.02,50),(.3,.01,25),(.3,.01,80)]:
        key=f'mae{c}_{lr}_{t}'
        w,h=net(z,r,u,k,dict(loss='mae',reg=c,lr=lr,epochs=t),7)
        out[key]=predict(u,k,w,n);hist[key]=h
    for eps in [.01,.05,.15]:
        t,d=target(r,u,k,eps)
        for alpha in [100,200,400]:
            if eps==.05 and alpha==200:continue
            w=Ridge(alpha).fit(z[:n],t,sample_weight=d.clip(0,4)).predict(z[n:]).clip(0,1)
            out[f'ratio{eps}_{alpha}']=predict(u,k,w,n)
    for key in ['smooth_8','plain_8']:
        rows=list(arm[key])
        for seed in range(37,100,10):
            w,h=net(z,r,u,k,configs[key],seed);hist[key+str(seed)]=h;rows.append(predict(u,k,w,n))
        out[key+'_5']=np.stack(rows[:5]);out[key+'_10']=np.stack(rows)
    for key,cols in [('noSpec',[j for j in range(16) if j not in [11,12]]),('noClin',list(range(5,16))),
        ('noDiff',[j for j in range(16) if j not in [7,8,13]]),('noUncertainty',[j for j in range(16) if j not in [9,10,15]])]:
        w,h=net(z[:,cols],r,u,k,configs['mae_0'],7)
        out[key]=predict(u,k,w,n);hist[key]=h
    np.savez(path/'history.npz',**hist)
    return out,dict(arms=sorted(out))
if __name__=='__main__':run('P6R',refine,['p6_refine.py','p6_objective.py'])
