"""Compare real LEAD layer outputs and segment summaries on a common train-only basis."""
from p4_run import *
from p4_repr import attention
from sklearn.metrics import r2_score
def prepare():
    layers=[];segments=[];delta=[]
    for i in range(210):
        m,d=read(private/f'layer{i}')
        assert m['sig']==sha('p4_layers.py')
        delta.append(m['delta'])
        segments.append(d['seg'])
        layers.append([d[k] for k in ['early','middle','late']]+[d['seg'].mean(0)])
    print('max delta',max(delta),flush=True)
    return np.stack(layers).astype(float),segments
def compare(f,path):
    n=f.n;out={};meta={};logs={}
    def ridge(k,v):
        a=std(v,n);reg=Ridge(4*a.shape[1]).fit(a[:n],f.r)
        out[k]=reg.predict(a[n:]);meta[k]=a.shape[1]+1
    z=layers[f.u];reps=[]
    for j,k in enumerate(['early','middle','late','last']):
        v=z[:,j];ridge(k,v)
        a=std(v,n);aux=np.c_[y[f.a],f.aux[:n]]
        p=Ridge(10240).fit(a[:n],aux).predict(a[n:])
        out[k+'_moca']=p[:,0]-f.anchor[n:]
        logs[k]=p[:,1:]
        reps.append(a@np.linalg.svd(a[:n],full_matrices=False)[2][:16].T)
    ridge('layerMean',z.mean(1));ridge('concatPC',np.column_stack(reps))
    full=std(z.reshape(len(z),-1),n).reshape(z.shape)
    common=full.mean(1)
    proj=np.linalg.svd(common[:n],full_matrices=False)[2][:32].T
    tokens=full@proj
    tokens=tokens/tokens[:n].std((0,1)).clip(.00001)
    out['layerAttention'],logs['attention']=attention(f,tokens,np.ones(tokens.shape[:2],bool),'gate')
    preds=[]
    for seed in [7,17,27]:
        T.manual_seed(seed);w=T.nn.Parameter(T.zeros(4));net=T.nn.Linear(32,1)
        opt=T.optim.AdamW([w,*net.parameters()],lr=.01,weight_decay=.03);a=T.Tensor(tokens)
        history=[]
        for _ in range(40):
            p=net((a*w.softmax(0)[None,:,None]).sum(1)).flatten()
            loss=F.smooth_l1_loss(p[:n],T.Tensor(f.r))
            opt.zero_grad();loss.backward();opt.step();history.append(loss.item())
        logs['w'+str(seed)]=history;preds.append(net((a*w.softmax(0)[None,:,None]).sum(1)).flatten()[n:].detach().numpy())
    out['weighted']=np.stack(preds)
    seg=[segments[i] for i in f.u]
    ridge('meanSD',np.c_[z[:,3],np.stack([v.std(0) for v in seg])])
    ridge('median',np.stack([np.median(v,axis=0) for v in seg]))
    ridge('quartiles',np.stack([np.quantile(v,[.25,.75],axis=0).ravel() for v in seg]))
    ridge('reliability',np.stack([np.average(v,axis=0,weights=1/(np.linalg.norm(v-v.mean(0),axis=1)+1e-5)) for v in seg]))
    a=z[:,3];mat=np.linalg.svd(std(a,n)[:n],full_matrices=False)[2][:32].T
    seq=np.zeros((len(seg),max(map(len,seg)),32));mask=np.zeros(seq.shape[:2],bool)
    center=a[:n].mean(0);basis=mat/a[:n].std(0).clip(1e-8)[:,None]
    for i,v in enumerate(seg):
        seq[i,:len(v)]=(v-center)@basis;mask[i,:len(v)]=True
    seq/=seq[:n][mask[:n]].std(0).clip(1e-5)
    for mode in ['attention','clinical','gate']:out[mode],logs[mode+'MIL']=attention(f,seq,mask,mode)
    weights=mask[:n]/mask[:n].sum(1,keepdims=True)
    reg=Ridge(128).fit(seq[:n][mask[:n]],np.repeat(f.r,mask[:n].sum(1)),sample_weight=weights[mask[:n]])
    out['segment']=np.array([reg.predict(v[m]).mean() for v,m in zip(seq[n:],mask[n:])])
    for k in ['early','middle','late','last','layerMean','concatPC','weighted','gate','clinical']:
        out['mix_'+k]=.8*old(f).mean(0)+.2*out[k]
    np.savez(path/'probes.npz',target=f.aux[n:],**logs)
    return out,meta
if __name__=='__main__':
    layers,segments=prepare()
    run('P24_25',compare,['p4_multilevel.py','p4_repr.py','p4_layers.py'])
    rows=[]
    for i in range(1,6):
        d=[np.load(private/f'P24_25_{i}_{j}'/'probes.npz') for j in range(4)]
        join=lambda k:np.concatenate([p[k] for p in d])
        for k in ['early','middle','late','last']:
            tar,alpha=r2_score(join('target'),join(k),multioutput='raw_values')
            rows.append(dict(dev=i,layer=k,tar=tar,alpha=alpha))
    pd.DataFrame(rows).to_csv('P24_probes.csv',index=False)
