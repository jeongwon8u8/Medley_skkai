"""Matched batched neural arms. Clinical votes exclude the labelled patient."""
from direction_screen import *
from sklearn.model_selection import KFold
from sklearn.neural_network import MLPRegressor

def anchors(a,b):
    c=clinical(a,np.r_[a,b]);t=y[a]-y[a].mean()
    return np.array([MLPRegressor(hidden_layer_sizes=(16,8),activation='tanh',solver='adam',learning_rate_init=.01,
        max_iter=80,tol=1e-4,random_state=s).fit(c[:len(a)],t).predict(c[len(a):])+y[a].mean() for s in (7,17,27,37,47)])

def votes(a):
    p=np.empty((5,len(a)))
    for tr,va in KFold(4,shuffle=True,random_state=42).split(a):
        p[:,va]=anchors(a[tr],a[va])
    return p

arms=['control','P16_soft','P16_smooth','P16_weight','P16_curriculum','P13_contrast','P15_all','P15_near','P15_opposite','P15_large','P15_cohort','P17_separate','P17_focal','P17_hard','P19_dro','P19_smooth','P19_equal']
def train(f,path,settings):
    n=f.n
    labels=path/f'votes{f.j}.npz'
    if not labels.exists():np.savez(labels,p=votes(f.a))
    soft=T.tensor((y[f.a]>np.load(labels)['p']).mean(0),dtype=T.float32)
    conf=(2*soft-1).abs()
    r=T.tensor(f.r,dtype=T.float32);t=(r>0).float()
    a=T.tensor(f.anchor[:n],dtype=T.float32)
    cohort=T.tensor(f.cohort[:n])
    X=T.tensor(np.c_[f.pc[:,:32],f.anc,f.pc[:,:4]*f.anc,.5*f.z],dtype=T.float32)
    names=settings['arms'];seeds=settings['seeds'];K=len(seeds)
    params=[]
    gens=[T.Generator().manual_seed(s) for s in seeds]
    def layer(d,h):
        w=T.nn.Parameter(T.stack([T.randn(d,h,generator=g) for g in gens]).repeat(len(names),1,1)*(1.4/d**.5))
        b=T.nn.Parameter(T.zeros(len(w),1,h));params.extend([w,b])
        return lambda x:x@w+b
    enc=layer(X.shape[1],24);head=layer(24,2);other=layer(24,2)
    opt=T.optim.AdamW(params,lr=.006,weight_decay=.02)
    mask=T.tensor([key.startswith('P17') for key in names]).repeat_interleave(K)[:,None]
    def forward(x):
        h=F.gelu(enc(x));l,m=head(h).unbind(-1);d,b=other(h).unbind(-1)
        p=T.where(mask,(l-d).sigmoid(),l.sigmoid())
        q=p*F.softplus(m)-(1-p)*F.softplus(T.where(mask,b,m))
        return h,p,q
    g=(2*cohort+t.long());weights=T.ones(K,4)/4
    diff=r[:,None]-r;near=abs(a[:,None]-a)<=1
    same=t[:,None]==t
    masks=dict(all=diff!=0,near=near&(diff!=0),opposite=~same,large=abs(diff)>2,cohort=(cohort[:,None]==cohort)&(diff!=0))
    file=path/f'train{f.j}.pt';hist=[]
    if file.exists():
        st=T.load(file,weights_only=True)
        assert st['settings']==settings
        for w,v in zip(params,st['params']):w.data.copy_(v)
        opt.load_state_dict(st['opt']);hist=st['hist'];weights=st['dro']
    for epoch in range(len(hist),40):
        h,p,q=forward(X[:n]);losses=[]
        for j,key in enumerate(names):
            sl=slice(j*K,(j+1)*K);v=q[sl];prob=p[sl]
            label=soft if key=='P16_soft' else .9*t+.05 if key=='P16_smooth' else t
            ce=F.binary_cross_entropy(prob,label.expand_as(prob),reduction='none')
            extra=0
            if key=='P16_weight':ce=ce*(.5+conf)
            if key=='P16_curriculum':ce=ce*(.25+.75*conf) if epoch<20 else ce
            if key=='P13_contrast':
                z=F.normalize(h[sl],dim=-1);sim=z@z.transpose(1,2)
                w=near.float()*abs(r).clamp(max=1)[:,None]*abs(r).clamp(max=1)
                extra=.3*((T.where(same,1-sim,F.relu(sim-.1))*w).sum((1,2))/w.sum().clamp(min=1))
            if key.startswith('P15'):
                valid=masks[key[4:]]
                extra=.3*F.softplus(-(v[:,:,None]-v[:,None])*diff.sign())[:,valid].mean(1)
            if key=='P17_focal':ce=ce*(prob-t)**2*(1.5-.5*t)
            if key=='P17_hard':ce=ce*(1+((prob.detach()>.5)&(t==0)).float())
            if key.startswith('P19'):
                risk=T.stack([ce[:,g==i].mean(1) for i in range(4)],1)
                if key=='P19_dro':
                    weights=(weights* (.2*risk.detach()).exp());weights/=weights.sum(1,keepdim=True)
                    ce=4*risk*weights
                elif key=='P19_smooth':ce=4*risk*F.softmax(4*risk.detach(),1)
                else:ce=risk
            losses.append(F.smooth_l1_loss(v,r.expand_as(v),reduction='none').mean(1)+.5*ce.mean(1)+extra)
        loss=T.stack(losses);assert T.isfinite(loss).all()
        opt.zero_grad();loss.sum().backward();opt.step();hist.append(loss.detach())
        T.save(dict(params=params,opt=opt.state_dict(),hist=hist,dro=weights,settings=settings),file.with_suffix('.tmp'))
        os.replace(file.with_suffix('.tmp'),file)
    with T.no_grad():q=forward(X[n:])[2].reshape(len(names),K,-1).numpy()
    return dict(zip(names,q)),{k:dict(arm=k,seeds=seeds,width=24,epochs=40) for k in names}
if __name__=='__main__':
    execute('H',train,dict(arms=arms,seeds=[7,17,27]),dependencies=['direction_train.py','direction_screen.py'])
