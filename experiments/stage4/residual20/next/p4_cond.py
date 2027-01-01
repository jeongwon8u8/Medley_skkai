"""Correct the additive attention offset via multiplicative segment conditioning."""
from p4_multilevel import prepare
from p4_search import *
from p4_repr import prepare as spectra
def conditional(f,path):
    n=f.n;out={};logs={}
    mat=[]
    for j in range(4):
        z=std(layers[f.u,j],n)
        mat.append(std(z@np.linalg.svd(z[:n],full_matrices=False)[2][:16].T,n))
    f.pc=np.column_stack(mat)
    out,meta=train(f,path,{'multilevel':configs['net6']})
    out['multilevelMix']=.85*old(f).mean(0)+.15*out['multilevel']
    for key,source in [('lead',segments),('spectral',windows)]:
        win=[source[i] for i in f.u];a=np.stack([w.mean(0) for w in win])
        proj=np.linalg.svd(std(a,n)[:n],full_matrices=False)[2][:32].T/a[:n].std(0).clip(1e-8)[:,None]
        seq=np.zeros((len(win),max(map(len,win)),32));mask=np.zeros(seq.shape[:2],bool)
        for i,v in enumerate(win):
            seq[i,:len(v)]=(v-a[:n].mean(0))@proj;mask[i,:len(v)]=True
        X=T.Tensor(seq/seq[:n][mask[:n]].std(0).clip(1e-5));M=T.tensor(mask);A=T.Tensor(f.anc)
        for use in [False,True]:
            name=key+('_conditioned' if use else '_control')
            ys=[]
            for seed in (7,17,27):
                T.manual_seed(seed)
                net=nn.ModuleList([nn.Linear(32,12),nn.Linear(1,12),nn.Linear(12,1),nn.Linear(12,1)])
                opt=T.optim.AdamW(net.parameters(),lr=.004,weight_decay=.03)
                def predict(k):
                    h=net[0](X[:k]).tanh()
                    logits=net[2](h*(1+net[1](A[:k]*int(use)).tanh()[:,None])).squeeze(-1)
                    w=logits.masked_fill(~M[:k],-1e6).softmax(1)
                    return net[3]((h*w[:,:,None]).sum(1)).flatten()
                hist=[]
                for epoch in range(25):
                    loss=F.smooth_l1_loss(predict(n),T.Tensor(f.r))
                    opt.zero_grad();loss.backward();opt.step();hist.append(loss.item())
                logs[name+str(seed)]=hist
                ys.append(predict(len(X))[n:].detach().numpy())
            out[name]=np.stack(ys);meta[name]=sum(p.numel() for p in net.parameters())
    np.savez(path/'loss.npz',**logs)
    return out,meta
if __name__=='__main__':
    layers,segments=prepare();windows,_=spectra()
    run('P4C',conditional,['p4_cond.py','p4_multilevel.py','p4_search.py','p4_adapter.py'])
