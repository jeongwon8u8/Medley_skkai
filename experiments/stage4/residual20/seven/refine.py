import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[3]/'stage3/medley_analysis/guard'))
from baseline import P,load,grid
import numpy as np,torch,json,time
from scipy.optimize import minimize
torch.set_num_threads(1)
t=time.monotonic()
X,ids,y,folds=load(7)
src=P/'inner07'
out=P/'refine07';out.mkdir(exist_ok=True)
summ=[]
for i in range(1,6):
    batch=[]
    for j in range(4):
        f=np.load(src/f'o{i}_i{j}.npz')
        a,b,r,v=f['a'],f['idx'],f['r'],f['v']
        assert not set(np.r_[a,b])&set(folds[i-1][2])
        x=X[a];sd=x.std(0);sd[sd==0]=1
        q=(X[b]-x.mean(0))/sd;x=(x-x.mean(0))/sd
        U,s,V=np.linalg.svd(x,full_matrices=False)
        F=U*s;G=q@V.T
        sc=max(.1,1.4826*np.median(abs(r-np.median(r))))
        preds={'R56':grid(x,r,q,np.logspace(-1,7,56))}
        hh=[]
        for mult in [.5,1,1.5,2]:
            delta=mult*sc
            for alpha in np.logspace(2,7,14):
                def fun(u):
                    e=F@u[:-1]+u[-1]-r
                    h=np.clip(e,-delta,delta)
                    return e@h-.5*(h@h)+.5*alpha*(u[:-1]@u[:-1]),np.r_[F.T@h+alpha*u[:-1],h.sum()]
                opt=minimize(fun,np.r_[np.zeros(len(s)),np.median(r)],jac=True,method='L-BFGS-B',options={'maxiter':1500,'maxcor':30})
                assert opt.success
                hh.append(G@opt.x[:-1]+opt.x[-1])
        preds['H56']=np.column_stack(hh)
        # Same 4 PC/width choices, seeds and full-batch training for both paths
        for tag in ['N0','HY0']:
            k=10 # prespecified 10^4
            target=r if tag=='N0' else r-f['m'][:,k]
            yy=torch.tensor(target,dtype=torch.float32)
            vv=[]
            for rank in (16,32):
                for width in (8,16):
                    xx=torch.tensor(F[:,:rank]/F[:,:rank].std(0),dtype=torch.float32)
                    zz=torch.tensor(G[:,:rank]/F[:,:rank].std(0),dtype=torch.float32)
                    pred=[]
                    for seed in (7,17,27):
                        torch.manual_seed(seed)
                        net=torch.nn.Sequential(torch.nn.Linear(rank,width),torch.nn.GELU(),torch.nn.Linear(width,1))
                        torch.nn.init.zeros_(net[-1].weight);torch.nn.init.zeros_(net[-1].bias)
                        opt=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.01)
                        for epoch in range(60):
                            opt.zero_grad()
                            loss=torch.nn.functional.huber_loss(net(xx).flatten(),yy,delta=float(sc))
                            loss.backward()
                            torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
                            opt.step()
                        pred.append(net(zz).detach().numpy().ravel())
                    h=np.mean(pred,0)
                    vv.append(h if tag=='N0' else f['R1'][:,k]+.3*h)
            preds[tag]=np.column_stack(vv)
        np.savez(out/f'o{i}_i{j}.npz',**preds,idx=b,v=v)
        batch.append((preds,v))
    res={}
    for key in preds:
        e=np.stack([abs(p[key]-v[:,None]).mean(0) for p,v in batch])
        idx=int(e.mean(0).argmin())
        res[key]=[idx,float(e.mean(0)[idx]),e[:,idx].tolist()]
    summ.append(res)
    print(i,round(time.monotonic()-t,1),flush=True)
(out/'summary.json').write_text(json.dumps(summ))
for k in res:print(k,np.mean([e[k][1] for e in summ]))
