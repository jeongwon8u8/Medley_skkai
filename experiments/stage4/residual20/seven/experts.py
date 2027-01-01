"""Matched expert ablations with shared random draws and disjoint parameters."""
from direction import *
import pandas as pd
default=dict(rank=32,width=16,depth=1,spec=.5,interaction=1,drop=.1,init=1.4,lr=.006,ratio=1,wd=.02,
    cos=0,opt='AdamW',sign=.5,mag=.25,direct=0,harm=0,over=0,cal=0,confidence=0,
    balance=0,focal=0,separate=0,constant=0,single=0,neutral=0,scale=1)
changes=[{},dict(rank=8,width=4,spec=0,lr=.009),dict(rank=64,width=24,depth=2,cos=1),
    dict(rank=16,width=8,depth=2,wd=.005,drop=.2,ratio=2,separate=1),dict(spec=0,interaction=0),
    dict(init=.8,drop=0,opt='Adam',wd=.001),dict(lr=.025,opt='SGD',wd=.001,cos=1),
    dict(focal=1),dict(balance=1),dict(cal=.2),dict(mag=.05),dict(mag=.5),
    dict(sign=.25,over=.1),dict(sign=.5,over=.25),dict(sign=1,over=.5),
    dict(rank=64,width=24,depth=2,cos=1,sign=.25,direct=.1,over=.1),
    dict(rank=8,width=4,spec=0,lr=.009,balance=1,sign=.75,direct=.1),
    dict(focal=1,over=.1,cal=.1,confidence=.5),dict(confidence=.5),dict(confidence=1)]
changes+=[dict(sign=s) for s in [.125,.25,.375,.75,1,1.5]]
changes+=[{k:s} for k in ['direct','harm','over'] for s in [.05,.1,.25,.5]]
changes+=[dict(neutral=x) for x in [.25,.5,1,1.5]]
def profiles(i,tag):
    if tag=='E07':return {'expert@'+str(k):dict(default,**c) for k,c in enumerate(changes)}
    row=pd.read_csv('E07_selected.csv').query("model=='expert' and dev==@i").iloc[0]
    c=dict(default,**changes[int(row.trial.split('@')[1])])
    ab={'locked':{},'noDirection':dict(sign=0,direct=0,cal=0),'equalGate':dict(balance=0,constant=1),
        'oneMagnitude':dict(single=1),'noMagnitudeLoss':dict(mag=0),'noConfidence':dict(confidence=0),
        'noPenalty':dict(over=0,harm=0),'noInteractions':dict(interaction=0),'noSpectral':dict(spec=0),
        'linear':dict(depth=0,separate=0)}
    return {k:dict(c,**u) for k,u in ab.items()}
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
        if c['focal']:bce=bce*(p-y).square()
        loss=F.smooth_l1_loss(q,r.expand_as(q),reduction='none')
        loss=loss+c['sign']*bce*(r.abs()>c['neutral'])+c['direct']*F.softplus(-q*r.sign())
        loss=loss+c['mag']*(T.where(y.bool(),a,b)-abs(r)).abs()+c['cal']*(p-y).square()
        loss=loss+c['harm']*F.relu(abs(r-q)-abs(r))+c['over']*F.relu(q*r.sign()-2*abs(r))
        if c['confidence']:loss=loss+.5*(conf-target).square()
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
def main(tag):
    seeds=[7+10*k for k in range(5 if tag=='E07' else 10)]
    for i in range(1,6):
        conf=profiles(i,tag)
        sig=hashlib.sha256(b''.join(Path(p).read_bytes() for p in [__file__,'direction.py','study.py'])+json.dumps([conf,seeds]).encode()).hexdigest()
        dest=private/f'{tag}_{i}.zip'
        if dest.exists():
            with zipfile.ZipFile(dest) as z:assert json.loads(z.read('run.json'))['sig']==sig
            continue
        start=time.monotonic();out={};files=[]
        prior=np.load(private/f'E07_{i}.npz') if tag=='G07' else None
        if prior is not None:
            chosen=pd.read_csv('E07_selected.csv').query("model=='expert' and dev==@i").iloc[0].trial
        for j in range(4):
            f=Split(i,j);z=bases(f)
            out[str(j)+'_idx']=f.b
            cache={}
            for key,c in conf.items():
                h=hashlib.sha256((sig+str((i,j))+json.dumps(c)).encode()).hexdigest()
                if h not in cache:
                    blocks=[]
                    for startseed in range(0,len(seeds),5):
                        if prior is not None and startseed==0 and c==conf['locked']:
                            blocks.append(prior[str(j)+'_'+chosen])
                            continue
                        path=private/(h+'_'+str(startseed)+'.pt')
                        blocks.append(fit(f,z,c,seeds[startseed:startseed+5],path));files.append(path)
                    cache[h]=np.concatenate(blocks)
                out[str(j)+'_'+key]=cache[h]
        src=dest.with_suffix('.npz')
        assert all(np.isfinite(v).all() for v in out.values())
        np.savez_compressed(src,**out);files.append(src)
        with zipfile.ZipFile(dest.with_suffix('.tmp'),'w',zipfile.ZIP_DEFLATED,compresslevel=1) as zipout:
            for path in files:zipout.write(path,path.name)
            zipout.writestr('run.json',json.dumps(dict(sig=sig,profiles=conf,seeds=seeds,status='Completed',
                seconds=time.monotonic()-start,sha={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in files})))
        os.replace(dest.with_suffix('.tmp'),dest)
        print(tag,i,time.monotonic()-start,flush=True)
if __name__=='__main__':
    assert sys.argv[2] in ['E07','G07']
    main(sys.argv[2])
