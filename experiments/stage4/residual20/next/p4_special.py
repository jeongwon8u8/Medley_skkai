from p4_run import *
def specialist(f,path):
    n=f.n;r=T.Tensor(f.r);t=(r>0).float()
    v,res,_=nested(f);wrong=(v*res[:,None]<0).mean(1)
    harm=abs(res-v.mean(1))
    hard=T.Tensor(wrong+.25*np.minimum(harm,4))
    x=T.Tensor(np.c_[f.pc[:,:32],f.anc,f.pc[:,:4]*f.anc,.5*f.z])
    names=['shared','independent','mine','clip','joint','curriculum','sample','negative']
    K=3;params=[];gens=[T.Generator().manual_seed(s) for s in (7,17,27)]
    def layer(a,b):
        w=T.nn.Parameter(T.stack([T.randn(a,b,generator=g) for g in gens]).repeat(len(names),1,1)/a**.5)
        bias=T.nn.Parameter(T.zeros(len(w),1,b));params.extend([w,bias])
        return lambda v:v@w+bias
    up=layer(x.shape[1],16);dn=layer(x.shape[1],16);hu=layer(16,2);hd=layer(16,2)
    opt=T.optim.AdamW(params,lr=.005,weight_decay=.04)
    def forward(a):
        u=F.gelu(up(a));d=F.gelu(dn(a));d=T.cat([u[:K],d[K:]])
        l,m=hu(u).unbind(-1);b,c=hd(d).unbind(-1)
        p=((l-b)/2).sigmoid();m,c=F.softplus(m),F.softplus(c)
        return l,b,m,c,p*m-(1-p)*c
    history=[];T.manual_seed(42)
    for epoch in range(35):
        l,b,m,c,q=forward(x[:n])
        ce=(F.softplus(-l*r.sign())+F.softplus(b*r.sign()))/2
        loss=F.smooth_l1_loss(q,r.expand_as(q),reduction='none')+.5*ce+.15*(t*abs(m-abs(r))+(1-t)*abs(c-abs(r)))
        one=T.ones(n)
        freq=T.bincount(T.multinomial(abs(r)+.5,n,replacement=True),minlength=n).float()
        weights=T.stack([one,one,one+T.Tensor(wrong>.6),1+.4*hard.clamp(max=1),1+hard,1+hard*epoch/34,freq,1+hard*(1-t)]).repeat_interleave(K,0)
        loss=(loss*weights).sum(1)/weights.sum(1)
        opt.zero_grad();loss.sum().backward();opt.step();history.append(loss.detach().numpy())
    a=forward(x[n:])[-1].detach().numpy().reshape(len(names),K,-1)
    out=dict(zip(names,a));out.update({k+'_blend':.75*old(f).mean(0)+.25*v for k,v in list(out.items())})
    np.savez(path/'loss.npz',loss=history)
    return out,dict(params_per_seed=(x.shape[1]+1)*16*2+68,epochs=35,lr=.005,width=16)
if __name__=='__main__':run('P22_23',specialist,['p4_special.py'])
