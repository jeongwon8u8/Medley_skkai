"""P42 and P43 on the same stored cross-fitted actions. All targets are training-only."""
from p5_final import *
from torch import nn
def inputs(f,ch=20):
    d=stack(f) if ch==20 else read(private/f'P5seven_{f.i}_{f.j}')[1]
    _,ctrl=read(private/'P5_verified'/f'P5F{ch}_{f.i}_{f.j}')
    n=f.n;r=y[f.a]-d['base'][:n].flatten()
    z=std(d['z'],n).clip(-5,5);e=d['raw'];k=d['group'].ravel()
    for name,pars in locked.items():
        q,_=calibrated_gate(z,r,e,k,*pars)
        np.testing.assert_allclose(q,ctrl[name+'10'],atol=1e-5)
    return r,z,e,k,dict(P5=ctrl['MAE10'],Balance=ctrl['Balance10'])
def target(r,u,k,eps=.05):
    delta=k[:len(r)]-u[:len(r)]
    t=np.divide(r-u[:len(r)],delta,out=np.full(len(r),.4),where=abs(delta)>eps).clip(0,1)
    return t,abs(delta)
def net(z,r,u,k,cfg,seed):
    T.manual_seed(seed);n=len(r);width=cfg.get('width',0)
    mod=nn.Sequential(nn.Linear(z.shape[1],width),nn.GELU(),nn.Dropout(cfg.get('drop',.1)),nn.Linear(width,1)) if width else nn.Sequential(nn.Linear(z.shape[1],1))
    nn.init.constant_(mod[-1].bias,np.log(.4/.6));nn.init.zeros_(mod[-1].weight)
    opt=T.optim.AdamW(mod.parameters(),lr=cfg.get('lr',.01),weight_decay=cfg.get('wd',.03))
    x=T.Tensor(z);t,d=target(r,u,k,cfg.get('eps',.05));t=T.Tensor(t);d=T.Tensor(d)
    y0=T.Tensor(r);a=T.Tensor(u[:n]);b=T.Tensor(k[:n])
    def weight(x):
        p=mod(x).flatten()
        return (.4+p).clamp(0,1) if cfg.get('linear') else p.sigmoid()
    hist=[];lossname=cfg['loss']
    for epoch in range(cfg.get('epochs',50)):
        w=weight(x[:n]);q=a+w*(b-a)
        if lossname=='mae':loss=abs(q-y0).mean()
        elif lossname=='huber':loss=F.huber_loss(q,y0,delta=1.5)
        elif lossname=='smooth':loss=F.smooth_l1_loss(q,y0,beta=.3)
        elif lossname=='target':loss=((w-t)**2*d.clamp(max=4)).mean()
        elif lossname=='plain':loss=((w-t)**2).mean()
        loss=loss+cfg.get('reg',.3)*((w-.4)**2).mean()
        opt.zero_grad();loss.backward();opt.step();hist.append(loss.item())
    mod.eval()
    with T.no_grad():return weight(x[n:]).numpy(),hist
configs={f'{loss}_{w}':dict(loss=loss,width=w) for loss in ['mae','huber','smooth','target','plain'] for w in [0,8]}
configs.update(linear=dict(loss='mae',linear=True),shrink=dict(loss='mae',reg=2),free=dict(loss='mae',reg=0))
def predict(e,k,w,n):
    return e[...,n:]+w*(k[n:]-e[...,n:])
def objective(f,path):
    r,z,e,k,out=inputs(f);n=f.n;u=scale(e,1.15,.8).mean(1)
    t,d=target(r,u,k);hist={}
    for alpha in [0,20,200,2000]:
        for mode,v in [('plain',np.ones(n)),('weighted',d.clip(0,4)),('stable',d/(d+.25))]:
            pred=Ridge(alpha).fit(z[:n],t,sample_weight=v).predict(z[n:]).clip(0,1)
            out[f'target{alpha}_{mode}']=predict(u,k,pred,n)
    for key,cfg in configs.items():
        rows=[]
        for seed in ([7,17,27] if cfg.get('width') else [7]):
            w,h=net(z,r,u,k,cfg,seed);hist[key+str(seed)]=h;rows.append(predict(u,k,w,n))
        out[key]=np.stack(rows)
    out['fixed']=predict(u,k,.4,n)
    out['winner_nooffset']=predict(u,k,learn(z,r,u,k,200),n)
    np.savez(path/'history.npz',**hist)
    return out,dict(arms=configs,near=float((d<=.05).mean()))
if __name__=='__main__':run('P6O',objective,['p6_objective.py'])
