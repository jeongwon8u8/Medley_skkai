from p4_run import *
regions=[[0,1,2,3,4,5,6],[8,9,17,18],[12,13,19],[7,10,11,14],[15,16]]
def prepare():
    m,d=read(private/'signal');assert m['sig']==sha('p4_signal.py')
    windows=[d[f'w{i}'].reshape(-1,80) for i in range(210)]
    links={k+str(j):np.stack([d[f'{k}{i}_{j}'] for i in range(210)]) for k in ['c','p'] for j in [1,4,8,13]}
    return windows,links

def attention(f,z,mask,mode):
    n=f.n;X=T.Tensor(z);M=T.tensor(mask);A=T.Tensor(f.anc)
    out=[];history=[]
    for seed in [7,17,27]:
        T.manual_seed(seed)
        net=T.nn.ModuleList([T.nn.Linear(z.shape[-1],12),T.nn.Linear(12,12),T.nn.Linear(12,1),T.nn.Linear(12,1),T.nn.Linear(1,12)])
        opt=T.optim.AdamW(net.parameters(),lr=.004,weight_decay=.03)
        def predict(k):
            v=net[0](X[:k]).tanh()
            w=v+net[4](A[:k])[:,None] if mode=='clinical' else v
            if mode=='gate':w=w*net[1](v).sigmoid()
            p=net[2](w).squeeze(-1).masked_fill(~M[:k],-1e6).softmax(1)
            return net[3]((v*p[:,:,None]).sum(1)).flatten()
        for epoch in range(25):
            loss=F.smooth_l1_loss(predict(n),T.Tensor(f.r))
            opt.zero_grad();loss.backward();opt.step();history.append(loss.item())
        out.append(predict(len(z))[n:].detach().numpy())
    return np.stack(out),history
def representation(f,path):
    n=f.n;out={};meta={};hist={}
    def fit(k,x):
        z=std(x,n);meta[k]=z.shape[1]+1
        out[k]=Ridge(4*z.shape[1]).fit(z[:n],f.r).predict(z[n:])
        return out[k]
    lead=fit('lead',f.x);win=[windows[i] for i in f.u]
    a=np.stack([w.mean(0) for w in win])
    fit('mean',a);fit('meanSD',np.c_[a,[w.std(0) for w in win]])
    fit('median',np.stack([np.median(w,0) for w in win]))
    fit('quantiles',np.stack([np.quantile(w,[.1,.5,.9],axis=0).ravel() for w in win]))
    fit('reliable',np.stack([np.average(w,axis=0,weights=1/(.1+abs(w-np.median(w,0)).mean(1))) for w in win]))
    z=np.zeros((len(a),68,80));mask=np.zeros(z.shape[:2],bool)
    for i,w in enumerate(win):
        mask[i,:len(w)]=True;z[i,:len(w)]=(w-a[:n].mean(0))/a[:n].std(0)
    weights=mask[:n]/mask[:n].sum(1,keepdims=True)
    model=Ridge(320).fit(z[:n][mask[:n]],np.repeat(f.r,mask[:n].sum(1)),sample_weight=weights[mask[:n]])
    out['segment']=np.array([model.predict(v[m]).mean() for v,m in zip(z[n:],mask[n:])])
    for mode in ['attention','gate','clinical']:
        out[mode],hist[mode]=attention(f,z,mask,mode)
    raw=x[f.u].reshape(-1,20,128);reg=[]
    for i,cols in enumerate(regions):
        v=raw[:,cols].mean(1);reg.append(std(v,n))
        fit('region'+str(i),v)
        pr=LogisticRegression(C=.005).fit(reg[-1][:n],f.r>0).predict_proba(reg[-1][n:])[:,1]
        out['direction'+str(i)]=2*pr-1
    reg=np.stack(reg,1);out['regional'],hist['regional']=attention(f,reg,np.ones(reg.shape[:2],bool),'gate')
    out['globalRegional']=.5*lead+.5*fit('allRegions',reg.reshape(len(a),-1))
    fit('hemisphere',(raw[:,[0,2,3,7,8,11,12,15,17]]-raw[:,[1,6,5,10,9,14,13,16,18]]).reshape(len(a),-1))
    fit('channelPC',np.column_stack([std(v,n)@np.linalg.svd(std(v,n)[:n],full_matrices=False)[2][:4].T for v in raw.transpose(1,0,2)]))
    edges=np.triu_indices(20,1)
    for k,fn in [('cov',np.cov),('corr',np.corrcoef)]:
        mat=np.stack([fn(v) for v in raw])
        fit(k,mat[:,edges[0],edges[1]])
    for k,v in links.items():fit(k,v[f.u])
    adj=np.zeros_like(mat);adj[:,edges[0],edges[1]]=links['c8'][f.u]
    adj+=adj.transpose(0,2,1).copy()
    fit('graph',((adj/adj.sum(2,keepdims=True))@raw).reshape(len(a),-1))
    conn=fit('connectivity',np.column_stack([v[f.u] for v in links.values()]))
    out['leadConn']=.5*(lead+conn)
    np.savez(path/'loss.npz',**hist)
    return out,meta
if __name__=='__main__':
    from sklearn.linear_model import LogisticRegression
    x,_=features(20);windows,links=prepare()
    run('P25_27',representation,['p4_repr.py','p4_signal.py'])
