"""Focused regularization, fixed-weight and gate controls."""
from p5_gate import *
def learn(z,r,u,v,alpha):
    n=len(r);label=(abs(u[:n]-r)>abs(v[:n]-r)).astype(float)
    return Ridge(alpha).fit(z[:n],label).predict(z[n:]).clip(0,1)
def tune(f,path):
    n=f.n;d,r,z,a=design(f);out={};meta={};logs={}
    V=a['group'];u=a['up'];E=d['raw'].T
    L=gram(f.x);c=np.c_[f.anc,f.c];C=gram(c)-np.outer(c[:,-1],c[:,-1])/5
    conn=gram(std(connect[f.u],n));sp=gram(f.z)
    for name,coef,beta,gamma,alpha in [('std',256,.1,1,3),('lowC',32,.1,1,3),('highC',1024,.1,1,3),
        ('weak',256,.1,1,10),('strong',256,.1,1,1),('mid',256,.1,1,5),('noS',256,0,1,3),('noG',256,.1,0,3),
        ('half',256,.1,.5,3),('double',256,.1,2,3),('spec',256,.5,1,3)]:
        K=L+coef*C+beta*sp+gamma*conn
        k=solve(K,f.r,alpha)[n:]
        if name=='std':assert np.allclose(k,V[n:])
        for w in [.3,.45,.55,.65]:
            out[f'{name}_{w}']=(1-w)*scale(E[:,n:])+w*k
        if name=='std':
            for tau in ['huber1','huber2','irls']:
                for w in [.35,.5]:
                    b=robust(K,f.r,tau)
                    out[f'{tau}_{w}']=(1-w)*scale(E[:,n:])+w*b
    for alpha in [30,100,200,500,2000]:
        w=learn(z,r,u,V,alpha)
        for strength in [0,.5,1]:
            g=.45+strength*(w-.45)
            if strength==0 and alpha!=30:continue
            out[f'gate_{alpha}_{strength}']=(1-g)*scale(E[:,n:])+g*V[n:]
    for up,down in [(1,1),(1.15,1),(1.3,.8),(1.15,.8),(1.45,1),(1.3,1.2)]:
        ue=scale(E,up,down);g=learn(z,r,ue.mean(0),V,200)
        out[f'scale_{up}_{down}']=(1-g)*ue[:,n:]+g*V[n:]
    for key in ['noMissing','linear','global']:
        _,b=read(private/f'P5Cal_{f.i}_{f.j}'/key)
        shift=b['base'][n:]-f.anchor[n:]
        w=learn(z,r,u,V,200)
        out['transfer_'+key]=shift+(1-w)*scale(b['e'])+w*b['k']
        confidence=abs((b['e']>0).mean(0)-.5)*2
        out['adaptive_'+key]=shift+.7*scale(b['e'],1+.3*confidence)+.3*b['k']
    for i,(width,depth,lr,drop,wd,penalty,init) in enumerate([(4,1,.003,.2,.1,.4,'prior'),(8,2,.001,.1,.02,.2,'prior'),
        (16,1,.005,.3,.05,.5,'random'),(32,2,.002,.2,.1,.1,'random'),(8,1,.008,0,.03,.8,'prior')]):
        params=dict(width=width,depth=depth,lr=lr,drop=drop,wd=wd,penalty=penalty,init=init,prior=.45)
        rows=[]
        for seed in [7,17,27]:
            g,h=gate(z,r,u,V,seed,**params);rows.append((1-g)*u[n:]+g*V[n:]);logs[f'{i}_{seed}']=h
        out['neural'+str(i)]=np.array(rows);meta[str(i)]=params
    np.savez(path/'history.npz',**logs)
    return out,meta
if __name__=='__main__':
    from p4_repr import prepare
    connect=np.column_stack(list(prepare()[1].values()))
    run('P5T',tune,['p5_tune.py','p5_gate.py','p5_stack.py','p5_kernel.py'])
