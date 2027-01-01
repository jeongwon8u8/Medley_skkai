"""Reproduce the inner01 anchor exactly before scoring any alignment variant."""
from p6_objective import *
from sklearn.model_selection import StratifiedKFold
import torch
g=groups
def preprocess(a,b):
    def make(ix):
        c=C[ix].copy()
        c[:,0]=(c[:,0]-C[a,0].mean())/C[a,0].std()
        for key in np.unique(g[a]):
            v=C[a[g[a]==key],2]
            mask=g[ix]==key
            c[mask,2]=np.nan_to_num((c[mask,2]-np.nanmean(v))/np.nanstd(v))
        return c
    return make(a),make(b)
def clinical_fit(a,b):
    A,B=preprocess(a,b)
    torch.manual_seed(7)
    params=[]
    for m,n in [(4,16),(16,8),(8,1)]:
        for shape in [(10,m,n),(10,1,n)]:
            params.append(torch.nn.Parameter(torch.empty(shape).uniform_(-m**-.5,m**-.5)))
    def net(x):
        w,b,u,c,v,d=params
        return ((torch.nn.functional.gelu(x@w+b)@u+c)@v+d).squeeze(-1)
    xx=torch.tensor(A,dtype=torch.float32)
    yy=torch.tensor(y[a]-y[a].mean(),dtype=torch.float32)
    opt=torch.optim.AdamW(params,lr=.01,weight_decay=.01)
    history=[]
    for epoch in range(80):
        opt.zero_grad()
        loss=((net(xx)-yy)**2).mean(1)
        history.append(loss.detach().numpy())
        loss.sum().backward()
        opt.step()
    with torch.no_grad():
        pred=net(torch.tensor(B,dtype=torch.float32)).numpy()+y[a].mean()
    return pred,np.array(history)
def split(a,folds=4):
    return StratifiedKFold(folds,shuffle=True,random_state=42).split(a,groups[a])
def predict(a,b):
    v,h=clinical_fit(a,b);oof=np.zeros((10,len(a)))
    for tr,va in split(a):oof[:,va]=clinical_fit(a[tr],a[va])[0]
    return np.column_stack([oof,v]),h
def setup(f):
    n=f.n;d=cache('inner01',f.i,f.j)
    folder=private/f'P6anc_{f.i}_{f.j}';folder.mkdir(exist_ok=True)
    if not (folder/'run.json').exists():
        p,h=predict(f.a,f.b)
        delta=abs(p.mean(0)-f.anchor).max()
        print(f.i,f.j,delta,abs(p[:,n:].std(0)-d['spread']).max(),flush=True)
        assert delta<1e-4
        out=dict(p=p,h=h)
        for count in [4,6]:
            for j,(tr,va) in enumerate(split(f.a,count)):
                q,loss=predict(f.a[tr],f.a[va])
                out[f'pred{count}_{j}']=q;out[f'loss{count}_{j}']=loss
        commit(folder,out,dict(sig=sha(__file__),delta=delta))
    m,d=read(folder);assert m['sig']==sha(__file__)
    return d
if __name__=='__main__':
    x,s=features(20)
    for i in range(1,6):
        for j in range(4):setup(inner(x,s,i,j))
