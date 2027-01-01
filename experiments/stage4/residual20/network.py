"""20ch only. Batched independent trial/seed parameters; checkpoints remain private."""
from study import Split,private,write,std,cache
import torch
import numpy as np
from pathlib import Path
import json,hashlib,os
torch.set_num_threads(2)
def tensor(v):
    return torch.as_tensor(np.asarray(v),dtype=torch.float32)

def design(f):
    n=f.n
    pc=f.pc0[:,:32]
    spectral=np.column_stack([f.z,f.s.reshape(168,20,12)[:,:,8]])
    anchor=std(f.anchor[:,None],n)
    channel=[]
    for x in np.split(f.x,20,axis=1):
        v=np.linalg.svd(x[:n],full_matrices=False)[2][:2]
        channel.append(std(x@v.T,n))
    channels=np.column_stack(channel)
    return pc,spectral,anchor,channels

def fit(f,configs,seeds,tag,epochs=60):
    pc,spec,anc,ch=design(f)
    n=f.n
    cfg=[c for c in configs for _ in seeds]
    L=len(cfg);W=max(c['width'] for c in cfg);two=any(c['depth']==2 for c in cfg)
    def col(k):return tensor([c[k] for c in cfg]).view(-1,1,1)
    def flag(k,val):return tensor([c[k]==val for c in cfg]).view(-1,1,1)

    R=tensor(f.r).view(1,-1,1)
    inputs=[]
    for c in configs:
        arch=c['arch']
        mat=ch if arch=='channel' else pc[:,:c['rank']]
        if arch in ['spectral','joint','spectral_skip']:
            mat=np.c_[mat,spec[:,:c['specdim']]*c['specweight']]
        if arch in ['conditional','joint']:
            mat=np.c_[mat,anc,anc*pc[:,:4]]
        inputs.append(mat)
    D=max(x.shape[1] for x in inputs)
    Z=tensor([np.pad(x,((0,0),(0,D-x.shape[1]))) for x in inputs]).repeat_interleave(len(seeds),dim=0)
    dim=tensor([x.shape[1] for x in inputs]).repeat_interleave(len(seeds)).view(-1,1,1)
    width=col('width');mask=torch.arange(W)<width
    lr=col('lr');wd=col('wd');drop=col('drop')
    skip=col('skip')
    main=tensor(np.r_[f.m,f.mv]).view(1,-1,1)
    temp=f.scale
    torch.manual_seed(709+f.j+10*f.i)
    gens=[torch.Generator().manual_seed(k) for k in seeds]
    def normal(d,h):
        return torch.stack([torch.randn(d,h,generator=g) for g in gens]).repeat(len(configs),1,1)
    theta=[normal(D,W)*torch.sqrt(2/dim),torch.zeros(L,1,W),
           normal(W,2)*col('init'),torch.zeros(L,1,2)]
    if two:theta.extend([normal(W,W)*torch.sqrt(2/width),torch.zeros(L,1,W)])
    theta=[p.requires_grad_() for p in theta]
    mom=[torch.zeros_like(p) for p in theta];sq=[torch.zeros_like(p) for p in theta]
    relu=flag('act','relu');tanh=flag('act','tanh');ln=col('ln')
    def hidden(x,train):
        x=x*mask
        if ln.any():
            centered=(x-x.sum(-1,True)/width)*mask
            norm=centered/(centered.square().sum(-1,True)/width+1e-5).sqrt()
            x=torch.where(ln.bool(),norm,x)
        raw=x
        x=torch.where(relu.bool(),torch.relu(x),torch.nn.functional.gelu(x))
        if tanh.any():
            x=torch.where(tanh.bool(),torch.tanh(raw),x)
        if train and drop.any():x=x*(torch.rand_like(x)>=drop)/(1-drop)
        return x
    def model(ids,train):
        a,b,w,d=theta[:4]
        h=hidden(Z[:,ids]@a+b,train)
        if two:
            p,q=theta[4:]
            h=torch.where((col('depth')==2),hidden(h@p+q,train),h)
        pred=h@w+d
        return skip*main[:,ids]+col('eta')*pred[:,:,:1],pred[:,:,1:]
    delta=col('delta')*temp
    aux=col('aux');harm=col('harm')
    adam=flag('opt','adam');sgd=flag('opt','sgd')
    cosine=col('cosine');mini=col('mini').bool()
    assert mini.all() or not mini.any()
    bs=42 if mini.all() else n
    start=0;step=0;history=[];checkpoints=[]
    ident=hashlib.sha256(json.dumps([configs,seeds,epochs,tag,f.i,f.j,hashlib.sha256(Path(__file__).read_bytes()).hexdigest()]).encode()).hexdigest()
    ck=private/(ident+'.pt')
    if ck.exists():
        state=torch.load(ck,map_location='cpu',weights_only=True)
        start,step,history,checkpoints=state['epoch'],state['step'],state['history'],state['checkpoints']
        for src,dst in zip(state['weights'],theta+mom+sq):dst.data.copy_(src)
        torch.set_rng_state(state['rng'])
    for ep in range(start,epochs):
        total=0
        for ids in torch.randperm(n).split(bs):
            step+=1
            p,sign=model(ids,True)
            r=R[:,ids];e=(p-r).abs()
            cost=torch.where(e<=delta,.5*e.square(),delta*(e-.5*delta))
            cost=cost+harm*temp*torch.relu(e-abs(r)-.1*temp)
            cost=cost+aux*temp**2*torch.nn.functional.softplus(-r.sign()*sign)*(abs(r)>.25*temp)
            loss=cost.mean(1)
            total=total+loss.detach()
            loss.sum().backward()
            with torch.no_grad():
                rate=lr*(1-cosine*.5*(1-np.cos(np.pi*ep/epochs)))
                clip=(5/(sum(t.grad.square().sum((1,2),True) for t in theta)+1e-12).sqrt()).clamp(max=1)
                for t,m,v in zip(theta,mom,sq):
                    g=t.grad*clip+(adam+sgd)*wd*t
                    m.mul_(.9).add_(g,alpha=.1)
                    v.mul_(.999).addcmul_(g,g,value=.001)
                    update=torch.where(sgd.bool(),10*m,m/(1-.9**step)/((v/(1-.999**step)).sqrt()+1e-8))
                    t.mul_(1-rate*(1-adam-sgd)*wd).sub_(rate*update)
                    t.grad=None
        with torch.no_grad():
            v=model(slice(n,None),False)[0].squeeze(-1)
            assert torch.isfinite(v).all()
            history.append(torch.stack([total.ravel()*(bs/n),abs(v-tensor(f.v)).mean(1)],1))
            if (ep+1)%10==0:checkpoints.append(v.clone())
            dest=ck.with_suffix('.tmp')
            torch.save(dict(epoch=ep+1,step=step,weights=theta+mom+sq,rng=torch.get_rng_state(),
                            history=history,checkpoints=checkpoints),dest)
            os.replace(dest,ck)
    val=np.stack([q.numpy() for q in checkpoints]).reshape(-1,len(configs),len(seeds),42)
    # Select checkpoint on the mean across all inner folds later, never by outer test.
    return val.transpose(3,1,2,0),np.stack([h.numpy() for h in history])

def config(arch,k):
    return dict(arch=arch,rank=[16,32,32,16,32,16,16,32][k],width=[8,16,8,16,16,8,16,8][k],
        depth=1,act=['relu','gelu'][k%2],ln=0,drop=[0,.15,0,0,.15,0,.15,0][k],
        lr=[.003,.003,.006,.006,.0015,.0015,.003,.003][k],wd=[.01,.03][k%2],
        opt='adamw',cosine=0,mini=0,init=[0,.01][k%2],delta=[.5,.5,1,1,.5,1,1,.5][k],
        aux=.15 if arch=='direction' else 0,harm=0,specdim=12 if k<4 else 32,specweight=.5 if k%2 else 1.,
        skip=1 if arch=='second' else (.5 if arch in ('skip','spectral_skip') else 0.),
        eta=.3 if arch=='second' else 1.)
def screen(f):
    names=['direct','skip','second','conditional','channel','spectral','joint','direction']
    conf={key:[config(key,j) for j in range(8)] for key in names}
    vals,hist=fit(f,sum(conf.values(),[]),[7,17,27],'N20')
    return {**{key:vals[:,8*j:8*j+8,:,-1] for j,key in enumerate(names)},'loss_history':hist},conf
if __name__=='__main__':
    for i in range(1,6):write('N20',i,screen,__file__,dict(seeds=[7,17,27],epochs=60))
