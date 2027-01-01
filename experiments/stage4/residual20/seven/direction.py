"""Direction experiment. Local CPU only. No outer outcome read in candidate fitting."""
import numpy as np, torch as T, torch.nn.functional as F
from sklearn.linear_model import LogisticRegression,Ridge
from sklearn.model_selection import KFold
from scipy.special import expit
from study import Split,private,std
from pathlib import Path
import json,hashlib,os,sys,time,zipfile
T.set_num_threads(1)
names=['huber','mae','mse','sign','wrong','harm','over','D2','focal','cal','D3','D5','D6','D7']
def bases(f):
    x=np.c_[f.pc0[:,:16],std(f.anchor[:,None],f.n)]
    n=f.n
    z=np.zeros((len(x),6))
    # Direction and residual models fitted without the patient being scored.
    for a,b in list(KFold(4,shuffle=True,random_state=107).split(x[:n]))+[(np.arange(n),np.arange(n,len(x)))]:
        p=LogisticRegression(C=.02).fit(x[a],f.r[a]>0).predict_proba(x[b])[:,1]
        m=Ridge(alpha=10000).fit(f.x[a],f.r[a]).predict(f.x[b])
        nets=[]
        for seed in [7,17,27]:
            w=np.random.default_rng(seed).normal(size=(x.shape[1],32))
            h=np.tanh(x@w/4)
            nets.append(Ridge(alpha=80).fit(h[a],f.r[a]).predict(h[b]))
        z[b]=np.c_[p,m,np.mean(nets,0),np.std(nets,0),abs(m-np.mean(nets,0)),m*np.mean(nets,0)>0]
    return z
def low(f,z):
    n=f.n
    p,m,q,s,d,agree=z[n:].T
    out={}
    def add(k,v,prob):out[k]=np.stack([v,prob],1)[None]
    add('fixed',m,expit(m))
    add('logistic',2*p-1,p)
    prior=np.mean(f.r>0)
    for k,sg in [('up',1),('down',-1),('majority',1 if prior>=.5 else -1)]:
        add(k,np.full_like(p,.5*sg),np.full_like(p,prior if k=='majority' else float(sg>0)))
    for threshold in [0,.1,.2]:
        mismatch=(m*(p-.5)<0)&(abs(p-.5)>=threshold)
        for k,w in [('suppress',0),('reverse',-1),('shrink',.5)]:
            add('D4_'+k+str(threshold),m*np.where(mismatch,w,1),p)
    add('D4_keep',m,p)
    for scale in [.5,1,2]:
        w=expit(2-2*scale*s-scale*d)
        add('D8_rule'+str(scale),np.where(agree>0,(1-w)*m+w*q,(1-w)*m+w*q*.5),p)
    for a in [10,100,500]:
        a1,b1=z[:,1],z[:,2]
        features=np.c_[z[:,0]-.5,a1,b1,a1*z[:,5],b1*z[:,5],a1*z[:,3],b1*z[:,3],a1*z[:,4],b1*z[:,4]]
        add('D8_stack'+str(a),Ridge(alpha=a).fit(features[:n],f.r).predict(features[n:]),p)
    return out
def train(f,z,c,seeds,path):
    n=f.n
    rank,width,depth=c['shape']
    if rank==0:
        # trainable raw EEG projection expressed in the training row span
        x=f.x@f.x[:n].T/f.x.shape[1]
    else:
        assert rank<=n-1
        x=std(f.pc[:,:rank],n)
    if c.get('clinical',True):x=np.c_[x,std(f.anchor[:,None],n)]
    if c.get('spec'):x=np.c_[x,.5*f.z]
    X=T.tensor(x,dtype=T.float32)
    r=T.tensor(f.r,dtype=T.float32)
    a=T.tensor([-1.5,-.75,-.3,0.,.3,.75,1.5])
    # Fixed candidate actions cannot fit any patient. No in-sample model predictions.
    gain=r.abs()[:,None]-(r[:,None]-a).abs()
    B=len(names);K=len(seeds)
    gens=[T.Generator().manual_seed(s) for s in seeds]
    def init(d,h,scale):
        return T.stack([T.randn(d,h,generator=g) for g in gens]).repeat(B,1,1)*scale
    def layer(d,h,scale):
        return [T.nn.Parameter(init(d,h,scale)),T.nn.Parameter(T.zeros(B*K,1,h))]
    hidden=[]
    dim=X.shape[1]
    for _ in range(depth):
        hidden.extend(layer(dim,width,c.get('init',1.4)/dim**.5));dim=width
    if c.get('separate'):hidden.extend(layer(dim,dim,1/dim**.5))
    direction=layer(dim,1,.05)
    mag=layer(dim,10,.05)
    params=hidden+direction+mag
    lr=c.get('lr',.008)
    opt=getattr(T.optim,c.get('opt','AdamW'))([{'params':hidden+mag},{'params':direction,'lr':lr*c.get('ratio',1)}],lr=lr,weight_decay=c.get('wd',.02))
    sched=T.optim.lr_scheduler.CosineAnnealingLR(opt,40)
    T.manual_seed(165+f.j)
    def forward(x,training):
        h=x.unsqueeze(0).expand(B*K,-1,-1)
        for j in range(depth):
            h=F.dropout(F.gelu(h@hidden[2*j]+hidden[2*j+1]),c.get('drop',.1),training)
        g=F.gelu(h@hidden[-2]+hidden[-1]) if c.get('separate') else h
        l=(g@direction[0]+direction[1]).reshape(B,K,-1)
        o=(h@mag[0]+mag[1]).reshape(B,K,-1,10)
        p=l.sigmoid()
        raw=o[...,0];m=F.softplus(raw)
        conf=o[...,1].sigmoid()
        tri=T.stack([-l,o[...,2],l],-1).softmax(-1)
        expert=p*m-(1-p)*F.softplus(o[...,1])
        q=(2*p-1)*m
        vals=T.cat([raw[:7],q[7:10],((tri[10,...,2]-tri[10,...,0])*m[10])[None],expert[11:12],
                    (q*conf)[12:13],(o[13,...,3:].softmax(-1)*a).sum(-1)[None]])
        return vals,l,o,m,tri,conf
    start=0;hist=[]
    if path.exists():
        state=T.load(path,weights_only=True)
        for w,v in zip(params,state['params']):w.data.copy_(v)
        opt.load_state_dict(state['opt']);sched.load_state_dict(state['sched'])
        T.set_rng_state(state['rng']);hist=state['hist'];start=len(hist)
    y=(r>0).float();th=c.get('th',.5)
    target=T.tensor((z[:n,0]>.5)==(f.r>0),dtype=T.float32)
    for epoch in range(start,40):
        opt.zero_grad()
        q,l,o,m,t,conf=forward(X[:n],True)
        e=(q-r).abs()
        hub=F.smooth_l1_loss(q,r.expand_as(q),reduction='none')
        bce=F.softplus(-l*r.sign())
        weight=c.get('sign',.5);harm=c.get('harm',.5)
        magloss=F.smooth_l1_loss(m,r.abs().expand_as(m),reduction='none')
        wrong=F.relu(-q*r.sign())
        excess=F.relu(q*r.sign()-2*r.abs())
        base=hub+weight*bce+c.get('mag',.25)*magloss
        cls=T.where(r.abs()<th,1,2*y).long()
        losses=[hub[0],e[1],e[2].square(),hub[3]+weight*F.softplus(-q[3]*r.sign()),
            hub[4]+harm*wrong[4],hub[5]+harm*F.relu(e[5]-r.abs()),hub[6]+harm*excess[6],
            base[7],base[8]+weight*bce[8]*((1-(-bce[8]).exp()).square()-1),
            base[9]+weight*(l[9].sigmoid()-y).square(),
            hub[10]-weight*t[10].gather(-1,cls[None,:,None].expand(K,-1,1)).squeeze(-1).clamp_min(1e-7).log()+.25*magloss[10],
            hub[11]+weight*bce[11]+.25*(F.softplus(T.where(y.bool(),o[11,...,0],o[11,...,1]))-r.abs()).abs(),
            base[12]+.5*(conf[12]-target).square(),(o[13,...,3:]-gain).square().mean(-1)]
        loss=T.stack(losses)
        if c.get('combo'):loss=loss+harm*wrong
        loss=loss.mean(-1)
        assert T.isfinite(loss).all()
        loss.sum().backward();opt.step()
        if c.get('cos'):sched.step()
        hist.append(loss.detach())
        tmp=path.with_suffix('.tmp')
        T.save(dict(params=[w.detach() for w in params],opt=opt.state_dict(),sched=sched.state_dict(),rng=T.get_rng_state(),hist=hist),tmp)
        os.replace(tmp,path)
    with T.no_grad():
        q,l,o,m,t,conf=forward(X[n:],False)
        prob=l.sigmoid()
        prob[:7]=q[:7].sigmoid()
        prob[10]=t[10,...,2]+.5*t[10,...,1]
        prob[13]=q[13].sigmoid()
        outputs={}
        def add(name,p,v):outputs[name]=T.stack((v,p),-1).numpy()
        for i,key in enumerate(names):
            if key=='D3':
                for cutoff in [0,.35,.5]:
                    on=(t[i].argmax(-1)!=1)&(t[i].amax(-1)>=cutoff)
                    add(key+'_'+str(cutoff),prob[i],q[i]*on)
            elif key=='D7':
                u=o[i,...,3:]
                for margin in [0,.05,.15]:
                    best=u.argmax(-1)
                    add(key+'_'+str(margin),prob[i],a[best]*(u.amax(-1)>margin))
            else:add(key,prob[i],q[i])
        return outputs
def run(tag,profiles,seeds):
    sig=hashlib.sha256(Path(__file__).read_bytes()+Path('study.py').read_bytes()+json.dumps([profiles,seeds,tag]).encode()).hexdigest()
    for i in range(1,6):
        dest=private/f'{tag}_{i}.zip'
        if dest.exists():
            with zipfile.ZipFile(dest) as z:assert json.loads(z.read('run.json'))['sig']==sig
            continue
        t=time.monotonic();files=[];out={}
        for j in range(4):
            f=Split(i,j);z=bases(f)
            items=low(f,z)
            for k,c in enumerate(profiles):
                path=private/f'{sig}_{i}_{j}_{k}.pt'
                vals=train(f,z,c,seeds,path);files.append(path)
                items.update({name+'@'+str(k):v for name,v in vals.items()})
            out.update({str(j)+'_'+key:v for key,v in items.items()})
            out[str(j)+'_idx']=f.b
        assert all(np.isfinite(v).all() for v in out.values())
        src=dest.with_suffix('.npz')
        np.savez_compressed(src,**out);files.append(src)
        with zipfile.ZipFile(dest.with_suffix('.tmp'),'w',zipfile.ZIP_DEFLATED,compresslevel=1) as z:
            for p in files:z.write(p,p.name)
            z.writestr('run.json',json.dumps(dict(sig=sig,profiles=profiles,seeds=seeds,seconds=time.monotonic()-t,
                status='Completed',sha={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in files})))
        os.replace(dest.with_suffix('.tmp'),dest)
        print(tag,i,round(time.monotonic()-t,1),flush=True)
if __name__=='__main__':
    run('D07',[dict(shape=[8,4,1]),dict(shape=[16,8,2],separate=True,ratio=2),
        dict(shape=[32,16,1],lr=.005),dict(shape=[64,32,2],spec=True,cos=True),
        dict(shape=[125,64,3],lr=.002,cos=True),dict(shape=[0,8,1],lr=.003),
        dict(shape=[16,4,0],drop=0,lr=.012)],[7,17,27])
