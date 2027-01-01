import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[3]/'stage3/medley_analysis/guard'))
"""7ch direct residual, vectorized 3 seeds per configuration, CPU."""
from baseline import P,load
import numpy as np,torch,json,time,itertools
torch.set_num_threads(1)
torch.manual_seed(7)
start=time.monotonic()
X,ids,y,folds=load(7)
out=P/'neural07';out.mkdir(exist_ok=True)
rng=np.random.default_rng(7)
space=list(itertools.product([16,32],[8,16],['relu','gelu'],[.001,.003,.01],[.001,.03],[0,.2],['zero','small'],[.5,1.5]))
coarse=[space[k] for k in rng.choice(len(space),32,replace=False)]
def fit(F,G,r,configs):
    cfg=[c for c in configs for _ in range(3)]
    def par(k):return torch.tensor([float(c[k]) for c in cfg],dtype=torch.float32).view(-1,1,1)
    lr,wd,drop=par(3),par(4),par(5)
    scale=max(.1,1.4826*np.median(abs(r-np.median(r))))
    delta=par(7)*scale
    y0=torch.tensor(r,dtype=torch.float32).view(1,-1,1)
    def init(seed):
        gen=torch.Generator().manual_seed(seed)
        return torch.randn(32,16,generator=gen),torch.randn(16,1,generator=gen)
    init3=[init(k) for k in [7,17,27]]
    a=torch.stack([c[0] for c in init3]*len(configs))*(2/par(0))**.5
    b=torch.zeros(len(cfg),1,16)
    w=torch.stack([c[1] for c in init3]*len(configs))*torch.tensor([.01 if c[6]=='small' else 0 for c in cfg]).view(-1,1,1)
    d=torch.zeros(len(cfg),1,1)
    params=[p.requires_grad_() for p in [a,b,w,d]]
    moms=[torch.zeros_like(p) for p in params];sqs=[torch.zeros_like(p) for p in params]
    relu=torch.tensor([c[2]=='relu' for c in cfg]).view(-1,1,1)
    mask=(torch.arange(16)<par(1))
    def inputs(z):return torch.tensor(z,dtype=torch.float32).unsqueeze(0)*(torch.arange(32)<par(0))
    xx,zz=inputs(F),inputs(G)
    def model(x,train):
        h=x@a+b
        h=torch.where(relu,torch.relu(h),torch.nn.functional.gelu(h))*mask
        if train:h=h*(torch.rand_like(h)>=drop)/(1-drop)
        return h@w+d
    for t in range(1,61):
        e=(model(xx,True)-y0).abs()
        loss=torch.where(e<=delta,.5*e.square(),delta*(e-.5*delta))
        loss.mean(1).sum().backward()
        with torch.no_grad():
            for p,m,v in zip(params,moms,sqs):
                m.mul_(.9).add_(p.grad,alpha=.1)
                v.mul_(.999).addcmul_(p.grad,p.grad,value=.001)
                p.mul_(1-lr*wd).sub_(lr*(m/(1-.9**t))/((v/(1-.999**t)).sqrt()+1e-8))
                p.grad=None
    return model(zz,False).detach().numpy().reshape(len(configs),3,-1).mean(1).T
summary=[]
for i in range(1,6):
    fs=[];ps=[]
    for j in range(4):
        f=np.load(P/'inner07'/f'o{i}_i{j}.npz')
        a,b=f['a'],f['idx']
        assert not set(np.r_[a,b])&set(folds[i-1][2])
        x=X[a];sd=x.std(0);sd[sd==0]=1
        q=(X[b]-x.mean(0))/sd;x=(x-x.mean(0))/sd
        U,s,V=np.linalg.svd(x,full_matrices=False)
        F=U[:,:32]*np.sqrt(len(a));G=(q@V[:32].T)*np.sqrt(len(a))/s[:32]
        fs.append((F,G,f['r']))
        ps.append((f['v'],b,fit(*fs[-1],coarse)))
    scores=np.mean([abs(v[:,None]-pred).mean(0) for v,b,pred in ps],0)
    fine=[]
    for k in scores.argsort()[:4]:
        for factor in [.5,.8,1.25,2]:
            c=list(coarse[k]);c[3]*=factor;fine.append(tuple(c))
    rec=[]
    for j,(v,b,pred) in enumerate(ps):
        q=np.column_stack([pred,fit(*fs[j],fine)])
        np.savez(out/f'o{i}_i{j}.npz',idx=b,v=v,N48=q,R56=np.load(P/'refine07'/f'o{i}_i{j}.npz')['R56'])
        rec.append(abs(q-v[:,None]).mean(0))
    e=np.stack(rec);k=int(e.mean(0).argmin())
    base=json.loads((P/'refine07'/'summary.json').read_text())[i-1]['R56']
    summary.append(dict(R56=base,N48=[k,float(e.mean(0)[k]),e[:,k].tolist()]))
    (out/f'configs{i}.json').write_text(json.dumps(coarse+fine))
    print(i,round(time.monotonic()-start,1),flush=True)
(out/'summary.json').write_text(json.dumps(summary))
