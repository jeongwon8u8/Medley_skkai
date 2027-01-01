from p4_search import *
def mix(f,path,ch):
    n=f.n
    e=ref(ch,f.i)[1]['Expert'][:,42*f.j:42*f.j+42]
    c=np.c_[f.anc,f.c];L=f.x@f.x.T/f.x.shape[1];C=c@c.T/c.shape[1]
    def kernel(v):return v[n:,:n]@np.linalg.solve(v[:n,:n]+3*np.eye(n),f.r)
    k=kernel(L+C)
    if ch==20:
        _,z=read(private/f'P4E_{f.i}_{f.j}')
        assert np.allclose(.7*e+.3*k,z['K_add3_0.3'])
        head=z['net6']
    else:head=train(f,path,{'base7':configs['net6']})[0]['base7']
    tail,cfg=train(f,path,{'extra':configs['net6']},list(range(37,100,10)))
    net=np.concatenate([head,tail['extra']]);out={}
    for size in [3,5,10]:
        out[f'net{size}']=net[:size]
        out[f'adaptMix{size}']=.85*e.mean(0)+.15*net[:size]
        out[f'kernelMix{size}']=.7*e[:size]+.3*k
        out[f'combined{size}']=.65*e[:size]+.25*k+.1*net[:size]
    out['upscale']=np.where(e>0,1.15*e,e)
    out['clinical']=np.zeros(len(f.b))
    out['eegOnly']=Ridge(1e4).fit(f.x[:n],y[f.a]).predict(f.x[n:])-f.anchor[n:]
    out['direct']=Ridge(1e4).fit(np.c_[f.x,c][:n],y[f.a]).predict(np.c_[f.x,c][n:])-f.anchor[n:]
    out['noKernelEEG']=.7*e+.3*kernel(C)
    out['noKernelClinical']=.7*e+.3*kernel(L)
    out['kernelOnly']=k
    ix=np.r_[np.random.default_rng(10).permutation(n),n+np.random.default_rng(10).permutation(len(f.b))]
    out['shuffleKernel']=.7*e+.3*kernel(L[ix][:,ix]+C)
    return out,cfg
def ablate(f,path):
    cfg={s:dict(configs['net6'],ablate=s) for s in ['lead','spec','direction','magnitude','adapter','aux','shuffle']}
    out,meta=train(f,path,cfg)
    _,z=read(private/f'P4F20_{f.i}_{f.j}')
    out['intact']=z['net3'];e=old(f)[:3]
    for key,v in list(out.items()):out['mix_'+key]=.85*e.mean(0)+.15*v
    _,b=read(private/f'P22_23_{f.i}_{f.j}')
    out['negative']=b['negative'];out['noMining']=b['independent'];out['shared']=b['shared']
    return out,meta
if __name__=='__main__':
    deps=['p4_final.py','p4_search.py','p4_adapter.py']
    for ch in [20,7]:run('P4F'+str(ch),lambda f,p:mix(f,p,ch),deps,ch)
    run('P4G',ablate,deps)
