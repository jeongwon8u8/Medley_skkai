from experts import T,F,np,std,os
def fit(f,z,c,seeds,path):
    n=f.n;K=len(seeds)
    r=T.tensor(f.r,dtype=T.float32)
    y=(r>0).float()
    target=T.tensor((z[:n,0]>.5)==(f.r>0),dtype=T.float32)
    anc=std(f.anchor[:,None],n)
    x=np.c_[f.pc0[:,:c['rank']],anc,c['interaction']*anc*f.pc0[:,:4],c['spec']*f.z]
    X=T.tensor(x,dtype=T.float32)[None].expand(K,-1,-1)
    gens=[T.Generator().manual_seed(s) for s in seeds]
    def layer(d,h,scale):
        w=T.stack([T.randn(d,h,generator=g) for g in gens])*scale
        return [T.nn.Parameter(w),T.nn.Parameter(T.zeros(K,1,h))]
    dim=x.shape[1];h=[]
    for j in range(c['depth']):
        h+=layer(dim,c['width'],c['init']/dim**.5);dim=c['width']
    g=layer(dim,1,.05);m=layer(dim,3,.05)
    if c['separate']:g+=layer(dim,dim,dim**-.5)
    params=h+g+m
    args=dict(momentum=.9) if c['opt']=='SGD' else {}
    opt=getattr(T.optim,c['opt'])([{'params':h+m},{'params':g,'lr':c['lr']*c['ratio']}],lr=c['lr'],weight_decay=c['wd'],**args)
    sched=T.optim.lr_scheduler.CosineAnnealingLR(opt,50)
    T.manual_seed(1039+f.j+seeds[0])
    def calc(v,training):
        for j in range(c['depth']):
            v=F.dropout(F.gelu(v@h[2*j]+h[2*j+1]),c['drop'],training)
        u=F.gelu(v@g[2]+g[3]) if c['separate'] else v
        l=(u@g[0]+g[1]).squeeze(-1)
        p=l.sigmoid() if not c['constant'] else .5+0*l
        a,b,t=(v@m[0]+m[1]).unbind(-1)
        a,b=F.softplus(a),F.softplus(b)
        if c['single']:b=a
        conf=t.sigmoid()
        q=(p*a-(1-p)*b)*(1+c['confidence']*(conf-.5))*c['scale']
        return q,p,l,a,b,conf
    hist=[]
    if path.exists():
        state=T.load(path,weights_only=True)
        for a,b in zip(params,state['params']):a.data.copy_(b)
        opt.load_state_dict(state['opt']);sched.load_state_dict(state['sched'])
        T.set_rng_state(state['rng']);hist=state['hist']
    for epoch in range(len(hist),50):
        opt.zero_grad()
        q,p,l,a,b,conf=calc(X[:,:n],True)
        bce=F.softplus(-l*r.sign())
        if c['balance']:bce=bce*.5/T.where(y.bool(),y.mean(),1-y.mean())
        if c.get('weighted'):bce=bce*T.where(y.bool(),.85,1.25)
        if c['focal']:bce=bce*(p-y).square()
        loss=F.smooth_l1_loss(q,r.expand_as(q),reduction='none')
        loss=loss+c['sign']*bce*(r.abs()>c['neutral'])+c['direct']*F.softplus(-q*r.sign())
        loss=loss+c['mag']*(T.where(y.bool(),a,b)-abs(r)).abs()+c['cal']*(p-y).square()
        loss=loss+c['harm']*F.relu(abs(r-q)-abs(r))+c['over']*F.relu(q*r.sign()-2*abs(r))
        if c['confidence']:loss=loss+.5*(conf-target).square()
        if c.get('asym'):loss=loss+F.relu(-q*r.sign())*T.where(y.bool(),.05,.25)
        loss=loss.mean(-1);assert T.isfinite(loss).all()
        loss.sum().backward();opt.step()
        if c['cos']:sched.step()
        hist.append(loss.detach())
        tmp=path.with_suffix('.tmp')
        T.save(dict(params=[w.detach() for w in params],opt=opt.state_dict(),sched=sched.state_dict(),rng=T.get_rng_state(),hist=hist),tmp)
        os.replace(tmp,path)
    with T.no_grad():
        q,p,*_=calc(X[:,n:],False)
        return T.stack([q,p],-1).numpy()
