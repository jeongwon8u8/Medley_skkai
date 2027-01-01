"""Aligned nested refits. No change to validation anchor or locked Expert."""
from p6_anchor import *
from transfer_controls import original
from p5_seven import get_conn
def action(f,e,spread):
    n=f.n;L=gram(f.x);K=L+256*gram(np.c_[f.anc,f.c]);k=solve(K,f.r)[n:]
    M=K-256/5*np.outer(f.c[:,-1],f.c[:,-1])+.1*gram(f.z)+gram(std(conn[f.u],n))
    u=e.mean(0);ee=Ridge(1e4).fit(f.x[:n],y[f.a]).predict(f.x[n:])-f.anchor[n:]
    z=np.c_[f.c[n:],f.anchor[n:],u,k,abs(u-k),u*k,(e>0).mean(0),spread,f.aux[n:],ee,np.linalg.norm(f.x[n:],axis=1),e.std(0)]
    return dict(u=e.T,k=solve(M,f.r)[n:],base=f.anchor[n:],z=z,idx=f.b)
def align(f,path):
    n=f.n;r,z,e,k,out=inputs(f);anc=setup(f);meta={}
    source=stack(f);u=scale(e,1.15,.8).mean(1)
    for count,size in [(4,10),(4,5),(6,10)]:
        key=f'fold{count}_mlp{size}'
        raw=source['raw'].copy();v=k.copy();b=source['base'].ravel().copy();feat=source['z'].copy()
        for j,(tr,va) in enumerate(split(f.a,count)):
            p=path/f'{key}_{j}';p.mkdir(exist_ok=True)
            if not (p/'run.json').exists():
                pred=anc[f'pred{count}_{j}'][:size]
                sub=build(x,s,f.a[tr],f.a[va],pred.mean(0),f.i,f.j)
                ee,_=original(sub,p,f.i)
                commit(p,action(sub,ee,pred[:,len(tr):].std(0)),dict(sig=sha(__file__)))
            m,d=read(p);assert m['sig']==sha(__file__) and np.array_equal(d['idx'],f.a[va])
            raw[va]=d['u'];v[va]=d['k'];b[va]=d['base'];feat[va]=d['z']
        rr=y[f.a]-b[:n];zz=std(feat,n).clip(-5,5)
        out[key]=calibrated_gate(zz,rr,raw,v,*locked['MAE'])[0]
        uu=scale(raw,1.15,.8).mean(1)
        w,h=net(zz,rr,uu,v,configs['mae_0'],7)
        out[key+'_direct']=predict_mix(uu,v,w,n)
        meta[key]=dict(anchor_delta=abs(b[:n]-source['base'][:n,0]).mean(),train_error=abs(rr).mean(),subtraining=[len(tr) for tr,_ in split(f.a,count)])
    return out,meta
if __name__=='__main__':
    from p6_objective import predict as predict_mix
    conn=get_conn(20);x,s=features(20)
    run('P6Align',align,['p6_anchor.py','p6_align.py','p6_objective.py','transfer_controls.py'])
