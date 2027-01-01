"""Full pipeline matched modalities. Same 32 input coordinates and same heads; no implicit EEG features in clinical paths."""
from p6_anchor import *
from p5_seven import get_conn
from p6_objective import predict as mix
modes=['clinical','eeg','basic','lead','spectral','connect','all']
def project(v,n,width=24):
    z=std(v,n)
    if z.shape[1]>width:
        z=std(z@np.linalg.svd(z[:n],full_matrices=False)[2][:width].T,n)
    # fixed expansion with no parameters. Preserve feature variance across arms.
    return np.tile(z,(1,1+width//z.shape[1]))[:,:width]
def batch(a,b,pred,seed=7):
    n=len(a);u=np.r_[a,b];anchor=pred.mean(0)
    c=clinical(a,u);A=std(anchor[:,None],n);ca=np.c_[A,c]
    lead=std(X[u],n);spec=std(S[u].mean(1),n);link=std(conn[u],n)
    rawpower=spec[:,:4]
    blocks={'clinical':[],'eeg':[lead,spec,link],'basic':[rawpower],'lead':[lead],'spectral':[spec],'connect':[link],'all':[lead,spec,link]}
    data=[];rows=[];targets=[];res={}
    for mode in modes:
        clinical_arm=mode!='eeg'
        v=blocks[mode]
        base=anchor if clinical_arm else np.full(len(u),y[a].mean())
        r=y[a]-base[:n];targets.append(r)
        G=256/5*(ca[:,:4]@ca[:,:4].T) if clinical_arm else np.zeros((len(u),len(u)))
        for xx in v:G+=(.1 if xx is spec else 1)*gram(xx)
        k=solve(G,r)[n:]
        pieces=[project(xx,n,24//len(v)) for xx in v] if v else [project(ca,n)]
        context=project(ca if clinical_arm else spec,n,8)
        z=np.column_stack(pieces+[context])
        assert z.shape==(len(u),32)
        data.append(z)
        meta=np.c_[ca,pred.std(0)] if clinical_arm else np.c_[spec[:,:5],np.zeros(len(u))]
        eeg=np.c_[np.linalg.norm(z[:,:24],axis=1),z[:,:3]]
        rows.append((base[n:],meta[n:],eeg[n:],k))
    # 3 paired initializations, independent parameters and equal patient weighting.
    count=len(modes);pars=[];gens=[T.Generator().manual_seed(s) for s in [seed,seed+10,seed+20]]
    def layer(d,h):
        w=nn.Parameter(T.stack([T.randn(d,h,generator=g) for g in gens]).repeat(count,1,1)/np.sqrt(d))
        bias=nn.Parameter(T.zeros(len(w),1,h));pars.extend([w,bias])
        return lambda x:x@w+bias
    l=layer(32,24);o=layer(24,3)
    D=T.Tensor(np.repeat(data,3,axis=0));r=T.Tensor(np.repeat(targets,3,axis=0))
    def forward(d):
        h,m,b=o(F.gelu(l(d))).unbind(2);p=h.sigmoid()
        return p*F.softplus(m)-(1-p)*F.softplus(b),h
    opt=T.optim.AdamW(pars,lr=.005,weight_decay=.03);history=[]
    for _ in range(35):
        q,h=forward(D[:,:n]);loss=(F.smooth_l1_loss(q,r,reduction='none')+.3*F.softplus(-h*r.sign())).mean(1)
        opt.zero_grad();loss.sum().backward();opt.step();history.append(loss.detach().numpy())
    raw=forward(D[:,n:])[0].detach().numpy().reshape(count,3,-1)
    for i,mode in enumerate(modes):
        base,meta,eeg,k=rows[i];e=raw[i];q=e.mean(0)
        res[mode]=np.c_[base,e.T,k,meta,eeg,q,k,q-k,abs(q-k),(e>0).mean(0),e.std(0)]
    return res,np.stack(history)
def matched(f,path):
    pred=setup(f);n=f.n;out={};hist={};D={}
    for h,(tr,va) in enumerate(list(split(f.a))+[(np.arange(n),np.arange(n,len(f.u)))]):
        p=pred[f'pred4_{h}'] if h<4 else pred['p']
        actions,hist[str(h)]=batch(f.u[tr],f.u[va],p)
        for key,v in actions.items():
            if key not in D:D[key]=np.empty((len(f.u),v.shape[1]))
            D[key][va]=v
    for key,v in D.items():
        base=v[:,0];u=scale(v[:,1:4],1.15,.8).mean(1);k=v[:,4]
        z=std(v[:,5:],n).clip(-5,5);r=y[f.a]-base[:n]
        w,_=net(z,r,u,k,configs['mae_0'],7)
        delta=base[n:]-f.anchor[n:]
        out[key+'_gate']=delta+mix(u,k,w,n)
        out[key+'_net']=delta+u[n:]
        out[key+'_kernel']=delta+k[n:]
        out[key+'_fixed']=delta+mix(u,k,.4,n)
    out['anchor']=np.zeros(len(f.b))
    np.savez(path/'history.npz',**hist)
    return out,dict(parameters=(32*24+24+24*3+3),seeds=3,gate=17)
if __name__=='__main__':
    X,_=features(20);conn=get_conn(20)
    run('P6M',matched,['p6_matched.py','p6_anchor.py','p6_objective.py'])
