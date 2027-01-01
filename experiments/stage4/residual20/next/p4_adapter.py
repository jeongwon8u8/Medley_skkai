from p4_run import *
from torch import nn
def model(f,c,seed,skip=''):
    T.manual_seed(seed);n=f.n;h=c.get('width',16);d=c.get('rank',32);mode=c['mode']
    a=f.pc[:,:d].copy();b=f.z.copy();anc=f.anc
    if skip=='shuffle':
        for sl in [slice(None,n),slice(n,None)]:
            order=np.random.default_rng(71).permutation(len(a[sl]));a[sl]=a[sl][order];b[sl]=b[sl][order]
    if skip=='lead':a*=0
    if skip=='spec':b*=0
    v=T.Tensor(a);ctx=T.Tensor(np.c_[anc,.5*b])
    if mode=='channel':v=T.Tensor(f.x.reshape(len(a),-1,128))
    d=v.shape[-1];rank=c.get('bottle',8)
    act=getattr(nn,c.get('act','GELU'))
    proj=nn.Sequential(nn.Linear(d,rank),act(),nn.Linear(rank,d))
    if c.get('zero'):nn.init.zeros_(proj[-1].weight);nn.init.zeros_(proj[-1].bias)
    if mode=='conditional':proj[0]=nn.Linear(d+1,rank)
    if mode=='linear':proj=nn.Linear(d,d)
    if mode=='lowrank':proj[1]=nn.Identity()
    dim=d+ctx.shape[1];layers=[]
    for j in range(c.get('depth',1)):
        layers.append(nn.Linear(dim,h))
        if c.get('norm'):layers.append(getattr(nn,c['norm'])(h))
        layers.extend([act(),nn.Dropout(c.get('drop',.1))]);dim=h
    trunk=nn.Sequential(*layers);head=nn.Linear(h,4)
    blocks=nn.ModuleList([proj,trunk,head])
    if mode=='direction':
        import copy
        other=copy.deepcopy(proj);blocks.append(other)
    def forward(sl):
        a=v[sl];x=ctx[sl]
        u=proj(T.cat([a,x[:,:1]],1) if mode=='conditional' else a)
        if skip=='adapter':u=u*0
        z=a+u if c.get('skip',True) else u
        if mode=='channel':z=z.mean(1)
        l,m,q,yhat=head(trunk(T.cat([z,x],1))).unbind(1)
        if mode=='direction':
            m=head(trunk(T.cat([a+other(a),x],1)))[:,1]
        return l,m,q,yhat
    opt=getattr(T.optim,c.get('opt','AdamW'))(blocks.parameters(),lr=c.get('lr',.004),weight_decay=c.get('wd',.02))
    r=T.Tensor(f.r);t=T.Tensor(y[f.a]-y[f.a].mean());task=c.get('task','joint')
    losslog=[];best=1e9
    for epoch in range(c.get('epochs',25)):
        blocks.train();l,m,q,p=forward(slice(None,n))
        loss=F.smooth_l1_loss(q,r);ce=F.softplus(-l*r.sign()).mean();mag=F.l1_loss(F.softplus(m),abs(r))
        direct=F.smooth_l1_loss(p,t)
        if task=='multi':loss=loss+.3*direct
        if task=='moca':loss=direct
        if task=='direction':loss=ce
        if task=='joint':
            if skip not in ['direction','aux']:loss=loss+c.get('sign',.5)*ce
            if skip not in ['magnitude','aux']:loss=loss+.15*mag
        opt.zero_grad();loss.backward();opt.step();losslog.append(loss.item())
        if c.get('stop'):
            if loss.item()<best-.001:best=loss.item();last=epoch
            elif epoch-last>=5:break
    blocks.eval()
    with T.no_grad():
        l,m,q,p=forward(slice(n,None))
        if task=='moca':q=p+y[f.a].mean()-T.Tensor(f.anchor[n:])
        if task=='direction':q=2*l.sigmoid()-1
        if task=='joint' and skip not in ['direction','magnitude','aux']:q=.5*q+.5*(2*l.sigmoid()-1)*F.softplus(m)
    return q.numpy(),sum(p.numel() for p in blocks.parameters()),losslog

base={m:dict(mode=m) for m in ['linear','bottleneck','channel','lowrank','conditional','direction']}
base.update({t+'_task':dict(mode='bottleneck',task=t) for t in ['moca','residual','direction','multi']})
def train(f,path,cfg,seeds=(7,17,27)):
    out={};meta={};logs={}
    for key,c in cfg.items():
        dest=path/(key+'.npz')
        if not dest.exists():
            results=[model(f,c,s,c.get('ablate','')) for s in seeds]
            np.savez(path/'pending_arm.npz',q=np.stack([v[0] for v in results]),params=results[0][1],sig=digest(c,seeds,sha(__file__)),
                **{str(s):v[2] for s,v in zip(seeds,results)})
            os.replace(path/'pending_arm.npz',dest)
        d=np.load(dest);assert str(d['sig'])==digest(c,seeds,sha(__file__))
        out[key]=d['q'];meta[key]=dict(**c,parameters=int(d['params']))
    return out,meta
if __name__=='__main__':run('P28',lambda f,p:train(f,p,base),['p4_adapter.py'])
