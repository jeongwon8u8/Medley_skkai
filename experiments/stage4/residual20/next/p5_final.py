"""Locked 20ch settings transferred unchanged to independently extracted 7ch features."""
from p5_refine import *
from p5_seven import get_conn
locked={'MAE':(1.15,.8,200,-.09,1.),'Balance':(1.,.8,200,.03,.9)}
def final(f,path,ch):
    n=f.n
    d=stack(f) if ch==20 else read(private/f'P5seven_{f.i}_{f.j}')[1]
    r=y[f.a]-d['base'][:n].ravel();z=std(d['z'],n).clip(-5,5)
    e=d['raw'];k=d['group'].ravel()
    _,prev=read(private/f'P4L{ch}_{f.i}_{f.j}')
    _,ctrl=read(private/f'P4F{ch}_{f.i}_{f.j}')
    out=dict(phase4=prev['fixed10'],clinical=ctrl['clinical'],EEG=ctrl['eegOnly'],direct=ctrl['direct'],groupAlone=k[n:])
    meta={}
    assert np.allclose(e[n:].T,ref(ch,f.i)[1]['Expert'][:,42*f.j:42*f.j+42])
    L=gram(f.x);c=np.c_[f.anc,f.c];C=256*gram(c);miss=256/5*np.outer(c[:,-1],c[:,-1])
    spec=.1*gram(f.z);G=gram(std(conn[f.u],n))
    M=L+C-miss+spec+G
    def predict(v):return solve(v,f.r)[n:]
    assert np.allclose(k[n:],predict(M))
    for name,pars in locked.items():
        up,dn,alpha,b,amp=pars
        q,w=calibrated_gate(z,r,e,k,*pars)
        if ch==20:
            _,prior=read(private/f'P5B_{f.i}_{f.j}')
            key='1.15_0.8_-0.09_1.0' if name=='MAE' else '1_0.8_0.03_0.9'
            np.testing.assert_allclose(q,prior[key])
        meta[name]=dict(config=pars,wmean=w.mean(),wsd=w.std(),features=z.shape[1])
        for count in [3,5,10]:
            small=e[:,:count]
            # Rebuild the gate features based on the prefix, leaving the underlying deterministic kernels fixed.
            features=d['z'].copy();mean=small.mean(1)
            features[:,5]=mean;features[:,7]=abs(mean-features[:,6]);features[:,8]=mean*features[:,6]
            features[:,9]=(small>0).mean(1);features[:,-1]=small.std(1)
            out[name+str(count)]=calibrated_gate(std(features,n).clip(-5,5),r,small,k,*pars)[0]
        delta=float(abs(q-out[name+'10']).max())
        meta[name]['prefix_delta']=delta
        assert delta<1e-5,delta
        if ch!=20:continue
        u=scale(e[n:].T,up,dn)
        for key,g in [('fixed30',.30),('fixed45',.45),('fixedTrain',np.clip((abs(scale(e[:n],up,dn).mean(1)-r)>abs(k[:n]-r)).mean()+b,0,1))]:
            out[name+'_'+key]=amp*((1-g)*u+g*k[n:])
        for key,m in [('noSpec',M-spec),('noConnectivity',M-G),('noEEG',C-miss),('noClinical',L+spec+G),('restoreMissing',M+miss)]:
            out[name+'_'+key]=amp*((1-w)*u+w*predict(m))
        out[name+'_noScale']=calibrated_gate(z,r,e,k,1.,1.,alpha,b,amp)[0]
        out[name+'_noOffset']=calibrated_gate(z,r,e,k,up,dn,alpha,0.,amp)[0]
        if amp!=1:out[name+'_noShrink']=q/amp
        for key,cols in [('clinicalGate',list(range(5))),('noSpectralGate',[i for i in range(z.shape[1]) if i not in [11,12]]),('predGate',list(range(5,11)))]:
            out[name+'_'+key]=calibrated_gate(z,r,e,k,*pars,cols=cols)[0]
    return out,meta
if __name__=='__main__':
    # Keep first scoring run intact. Only recompute metrics and predictions from stored base actions.
    import p4_run
    p4_run.private=private/'P5_verified'
    p4_run.private.mkdir(exist_ok=True)
    for ch in (20,7):
        conn=get_conn(ch)
        run('P5F'+str(ch),lambda f,p:final(f,p,ch),['p5_final.py','p5_seven.py','p5_refine.py'],ch)
