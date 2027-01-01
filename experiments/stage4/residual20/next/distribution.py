from common import *
import io
def tensor(a):return T.as_tensor(a,dtype=T.float32)
def profile(width=16,depth=1,rank=16,**kw):
    return dict(dict(width=width,depth=depth,rank=rank,style='plain',activation='gelu',norm=False,
        lr=.006,ratio=1.,wd=.02,opt='AdamW',cos=False,drop=.1,init=1.4,batch=256,epochs=42,
        scale=1.,mode='joint',projection='pc',heads='shared',sign=.35,mag=.15,risk=.0),**kw)
def inputs(f,c,extra=None):
    n=f.n;r=c['rank']
    if c['projection']=='pc':x=f.pc[:,:r]
    else:x=f.x@f.x[:n].T/f.x.shape[1]**.5
    return np.c_[x,f.anc,f.anc*f.pc[:,:4],extra if extra is not None else np.empty((len(x),0))]
def fit(f,folder,keys,c,seeds,extra=None,target=None,tag=''):
    # All heads in a batch have distinct parameters. Matching seeds share initial draws.
    n=f.n;w=c['width'];K=len(seeds);B=len(keys)
    X=tensor(inputs(f,c,extra));r=tensor(f.r if target is None else target)
    probs=tensor(f.cohort);aux=tensor(f.aux);size=X.shape[1]
    steps=c['epochs'];gens=[T.Generator().manual_seed(k) for k in seeds]
    def layer(d,h,scale):
        a=T.stack([T.randn(d,h,generator=g) for g in gens]).repeat(B,1,1)*scale
        return [T.nn.Parameter(a),T.nn.Parameter(T.zeros(B*K,1,h))]
    trunk=[];d=size
    if c['projection']!='pc':
        trunk+=layer(d,c['rank'],1/d**.5);d=c['rank']
    for j in range(c['depth']):
        trunk+=layer(d,w*(2 if c['style']=='gate' else 1),c['init']/d**.5);d=w
    head=layer(w,1,.04);other=layer(w,5,.04)
    if c['heads']!='shared':head+=layer(w,w,1/w**.5)
    if c['heads']=='separate':other+=layer(w,w,1/w**.5)
    params=trunk+head+other
    lr=c['lr']
    opt=getattr(T.optim,c['opt'])([dict(params=trunk+other),dict(params=head,lr=lr*c['ratio'])],lr=lr,
        weight_decay=c['wd'],**({'momentum':.9} if c['opt']=='SGD' else {}))
    sched=T.optim.lr_scheduler.CosineAnnealingLR(opt,steps)
    def act(x):return getattr(F,c['activation'])(x) if c['activation']!='tanh' else x.tanh()
    def model(ids,train):
        h=X[ids][None].expand(B*K,-1,-1)
        offset=0
        if c['projection']!='pc':h=h@trunk[0]+trunk[1];offset=2
        for j in range(c['depth']):
            k=j*2+offset
            u=h@trunk[k]+trunk[k+1]
            if c['style']=='gate':u,g=u.chunk(2,-1);u=u*g.sigmoid()
            if c['norm']:u=F.layer_norm(u,(w,))
            u=F.dropout(act(u),c['drop'],train)
            h=(u+h)*.70710678 if j and c['style']=='res' else u
        def output(p):
            hh=act(h@p[2]+p[3]) if len(p)>2 else h
            return hh@p[0]+p[1]
        return T.cat([output(head),output(other)],-1).view(B,K,-1,6)
    bins={'fixed':tensor([-3,-1,0,1,3]),'emp':tensor(np.quantile(r.numpy(),[.12,.32,.5,.68,.88]))}
    def criterion(key,o,t,ids,epoch):
        mu,b,d,e,l,h=o.unbind(-1)
        scale=.3+F.softplus(b+1.6)
        err=t-mu
        q=mu;p=mu.sigmoid();unc=T.ones_like(mu)
        if key in ['gauss','hetero','homogeneous','laplace']:
            if key=='homogeneous':scale=scale*0+float(r.std())
            loss=scale.log()+(err.abs()/scale if key=='laplace' else .5*(err/scale)**2)
            p=.5+.5*mu.sign()*(1-(-mu.abs()/scale).exp()) if key=='laplace' else T.special.ndtr(mu/scale)
            unc=scale
        elif key=='mix':
            left=mu-F.softplus(d);right=mu+F.softplus(e);a=l.sigmoid();s2=.3+F.softplus(h+1.6)
            u=F.logsigmoid(l)-scale.log()-.5*((t-left)/scale)**2
            v=F.logsigmoid(-l)-s2.log()-.5*((t-right)/s2)**2
            loss=-T.logaddexp(u,v)
            q=a*left+(1-a)*right
            p=a*T.special.ndtr(left/scale)+(1-a)*T.special.ndtr(right/s2)
            unc=(a*scale.square()+(1-a)*s2.square()+a*(1-a)*(right-left)**2).sqrt()
        elif key=='quantile':
            # strictly positive gaps maintain q.2 <= q.5 <= q.8
            lo=mu-F.softplus(b+1);hi=mu+F.softplus(d+1)
            diff=t[...,None]-T.stack([lo,mu,hi],-1)
            tau=tensor([.2,.5,.8]);loss=T.maximum(diff*tau,diff*(tau-1)).mean(-1)
            unc=(hi-lo)/2;p=(mu/unc.clamp_min(.1)).sigmoid()
        elif key in bins:
            edge=bins[key]
            logits=mu[...,None]-edge/scale[...,None]
            loss=(F.softplus(logits)-(t[...,None]>edge)*logits).mean(-1)
            q=mu*scale;p=mu.sigmoid();unc=scale
        elif key.startswith('weight') or key.startswith('refine') or key=='dual':
            weight={'weightAbs':abs(r),'weightRoot':abs(r).sqrt(),'weightLog':abs(r).log1p(),
                    'weightCap':abs(r).clamp(max=3)}.get(key,T.ones_like(r))
            weight=weight/weight.mean()
            p=mu.sigmoid();m=F.softplus(b)
            q=(2*p-1)*m
            if key=='dual':q=p*m-(1-p)*F.softplus(d)
            if key=='refineScale':q=q*(1+.35*d.tanh())
            if key=='refineRisk':q=q*(.5+abs(p-.5))
            cls=weight[ids]*F.softplus(-t.sign()*mu)
            reg=(abs(t)-m).abs()
            if c['mode']=='alternate':
                cls=cls*(epoch%2==0)*2;reg=reg*(epoch%2==1)*2
            if c['mode']=='staged' and epoch<steps//3:reg=reg*0
            loss=F.smooth_l1_loss(q,t.expand_as(q),reduction='none')+c['sign']*cls+c['mag']*reg
        elif key=='median':loss=.5*err.abs()
        else:
            if key=='branch':q=mu+.25*(2*probs[ids]-1)*b.tanh()
            loss=F.smooth_l1_loss(q,t.expand_as(q),reduction='none')
            if key.startswith('multi'):
                weight=float(key[5:])
                loss=loss+weight*((b-aux[ids,0])**2+(d-aux[ids,1])**2)/2
        loss=loss+c['risk']*F.relu((q-t).abs()-t.abs())
        return loss,q,p,unc
    ck=folder/(digest(f.j,keys,c,seeds,tag,sha(__file__))+'.pt')
    hist=[];T.manual_seed(109+f.j+seeds[0])
    if ck.exists():
        state=T.load(ck,weights_only=True)
        for p,v in zip(params,state['p']):p.data.copy_(v)
        opt.load_state_dict(state['opt']);sched.load_state_dict(state['sched'])
        hist=state['hist'];T.set_rng_state(state['rng'])
    for epoch in range(len(hist),steps):
        totals=[]
        for ids in T.randperm(n).split(c['batch']):
            opt.zero_grad();o=model(ids,True);ls=[]
            for k,key in enumerate(keys):
                cost=criterion(key,o[k],r[ids],ids,epoch)[0]
                if key in ['balance','worst'] and probs[ids].unique().numel()==2:
                    group=T.stack([cost[:,probs[ids]==v].mean(1) for v in [0,1]])
                    ls.append(group.mean(0) if key=='balance' else .5*group.mean(0)+.5*group.amax(0))
                else:ls.append(cost.mean(1))
            loss=T.stack(ls);assert T.isfinite(loss).all()
            loss.sum().backward();opt.step();totals.append(loss.detach())
        if c['cos']:sched.step()
        hist.append(T.stack(totals).mean(0))
        temp=ck.with_suffix('.tmp')
        T.save(dict(p=[p.detach() for p in params],opt=opt.state_dict(),sched=sched.state_dict(),hist=hist,rng=T.get_rng_state()),temp)
        os.replace(temp,ck)
    out={};configs={}
    with T.no_grad():
        ids=T.arange(n,len(X));o=model(ids,False)
        for k,key in enumerate(keys):
            # No validation labels in inference. Classification weights are only used in training.
            _,q,p,u=criterion(key,o[k],T.zeros(len(ids)),ids if not key.startswith(('weight','refine','dual')) else ids%n,steps)
            out[key]=q.numpy()*c['scale']
            out['aux_'+key+'_p']=p.numpy()
            if key.startswith('multi'):out['aux_'+key+'_phys']=o[k,:,:,1:3].permute(0,2,1).numpy()
            configs[key]=dict(c,seeds=seeds,parameters=sum(v.numel() for v in params)//(B*K),input=size,effective_rank=min(c['rank'],f.pc.shape[1]))
            if key in ['gauss','mix','laplace','quantile','hetero','homogeneous']:
                out[key+'Shrink']=out[key]*(2/(2+u.numpy()))
                configs[key+'Shrink']=dict(configs[key],shrink='2/(2+dispersion)')
                out['aux_'+key+'_dispersion']=u.numpy()
    return out,configs
def block(f,path,settings):
    out={};cfg={}
    for j,c in enumerate(settings['profiles']):
        vals,conf=fit(f,path,settings['keys'],c,settings['seeds'])
        for name,v in vals.items():out[name+'@'+str(j)]=v
        for name,v in conf.items():cfg[name+'@'+str(j)]=v
    return out,cfg
if __name__=='__main__':
    execute('A',block,dict(keys=['gauss','laplace','mix','median','quantile','fixed','emp','weightAbs','weightRoot','weightLog','weightCap','huber'],
        profiles=[profile(),profile(32,2,32,style='res',lr=.004,cos=True)],seeds=[7,17,27]),dependencies=[__file__])
