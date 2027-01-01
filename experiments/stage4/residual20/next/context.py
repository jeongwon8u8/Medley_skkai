from distribution import *
from scipy.spatial.distance import cdist
def neighbors(f,path):
    n=f.n;out={};cfg={}
    clinical_dist=cdist(f.c,f.c[:n],'sqeuclidean')/4
    eeg_dist=cdist(f.pc[:,:16],f.pc[:n,:16],'sqeuclidean')/16
    for w in [0,.25,.75]:
        d=(1-w)*clinical_dist[n:]+w*eeg_dist[n:]
        for k in [8,24]:
            key=f'P12knn@{w}_{k}';out[key]=f.r[d.argsort(1)[:,:k]].mean(1)[None]
            cfg[key]=dict(parameters=0,k=k,eeg=w,rank=16)
        for temp in [.5,2]:
            key=f'P12kernel@{w}_{temp}';a=np.exp(-d/temp)
            out[key]=((a@f.r)/a.sum(1))[None]
            cfg[key]=dict(parameters=0,temperature=temp,eeg=w,rank=16)
    # Learned query/key metric, trained with diagonal blocked. Only training residuals form values.
    xx=tensor(np.c_[f.c,f.pc[:,:16],f.anc]);r=tensor(f.r)
    net=T.nn.Parameter(T.stack([T.randn(21,8,generator=T.Generator().manual_seed(seed)) for seed in [7,17,27]])*.1)
    opt=T.optim.AdamW([net],lr=.01,weight_decay=.05);trace=[]
    for epoch in range(32):
        opt.zero_grad();z=(xx[:n]@net).tanh()
        a=(-T.cdist(z,z).square()).masked_fill(T.eye(n,dtype=T.bool),-T.inf).softmax(-1)
        loss=(a@r-r).abs().mean(1)
        loss.sum().backward();opt.step()
        trace.append(np.r_[loss.detach().numpy(),net.detach().numpy().ravel()])
    with T.no_grad():
        z=(xx@net).tanh()
        out['P12attention']=((-T.cdist(z[:,n:],z[:,:n]).square()).softmax(-1)@r).numpy()
    np.savez(path/f'metric{f.j}.npz',history=trace)
    cfg['P12attention']=dict(parameters=168,epochs=32,seeds=[7,17,27],lr=.01,wd=.05,width=8)
    return out,cfg
def stage(f,path,settings):
    results={};configs={}
    for tag,keys,extra in [('clinical',['hetero','homogeneous'],f.c),('plain',['multi0','multi0.05','multi0.2','balance','worst','branch'],None),('concat',['concat'],f.z)]:
        for k,c in enumerate(settings['profiles']):
            out,cfg=fit(f,path,keys,c,settings['seeds'],extra,tag=tag)
            for key,v in out.items():results[key+'@'+str(k)]=v
            for key,v in cfg.items():configs[key+'@'+str(k)]=dict(v,extra=tag)
    out,cfg=neighbors(f,path)
    return {**results,**out},{**configs,**cfg}
if __name__=='__main__':
    execute('C',stage,dict(seeds=[7,17,27],profiles=[profile(16,1,16),profile(24,2,32,style='res',cos=True)]),dependencies=[__file__,'distribution.py'])
    x,s=features(20)
    rows=[]
    for i in range(1,6):
        run,d=read(root/f'C_{i}')
        for j in range(4):
            f=inner(x,s,i,j);n=f.n
            near=cdist(f.c[n:],f.c[:n]).argsort(1)[:,:12]
            dist=cdist(f.pc[n:,:16],f.pc[:n,:16])
            ix=np.take_along_axis(near,np.take_along_axis(dist,near,1).argsort(1),1)
            r=y[f.b]-f.anchor[n:]
            for key in ['multi0','multi0.05','multi0.2']:
                for k in [0,1]:
                    aux=d[f'{j}_aux_{key}_phys@{k}'].mean(0).T
                    truth=f.aux[n:]
                    r2=1-((aux-truth)**2).mean(0)/truth.var(0)
                    rows.append(dict(dev=i,inner=j,key=key,trial=k,ratio_r2=r2[0],alpha_r2=r2[1],
                        near=abs(f.r[ix[:,:4]]-r[:,None]).mean(),far=abs(f.r[ix[:,-4:]]-r[:,None]).mean()))
    pd.DataFrame(rows).to_csv('C_probe.csv',index=False)
