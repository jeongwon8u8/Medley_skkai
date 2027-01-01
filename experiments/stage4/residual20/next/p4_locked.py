"""Fixed candidate, no re-selection on ablations or channel replication."""
from p4_run import *
def locked(f,path,ch):
    n=f.n;c=np.c_[f.anc,f.c]
    e=ref(ch,f.i)[1]['Expert'][:,42*f.j:42*f.j+42]
    def gram(z):return z@z.T/z.shape[1]
    L=gram(f.x);C=256*gram(c)
    def k(a):return a[n:,:n]@np.linalg.solve(a[:n,:n]+3*np.eye(n),f.r)
    v=k(L+C);s=np.where(e>0,e*1.3,e)
    out={f'fixed{j}':.7*s[:j]+.3*v for j in [3,5,10]}
    if ch==20:
        assert np.allclose(read(private/f'P4R_{f.i}_{f.j}')[1]['c256_u1.3'],out['fixed10'])
    ix=np.r_[np.random.default_rng(71).permutation(n),n+np.random.default_rng(71).permutation(len(f.b))]
    for key,g in [('noEEG',C),('noClinical',L),('noAnchor',L+256*gram(f.c)),('anchorOnly',L+256*gram(f.anc)),
                  ('shuffle',L[ix][:,ix]+C),('noMotor',L+256*gram(c[:,:3]))]:
        out[key]=.7*s+.3*k(g)
    out.update(noScale=.7*e+.3*v,noMix=s,kernelAlone=v,postAverage=.7*np.where(e.mean(0)>0,e.mean(0)*1.3,e.mean(0))+.3*v)
    return out,dict(alpha=3,clinical_weight=256,up=1.3,blend=.3,ch=ch)
if __name__=='__main__':
    for ch in [20,7]:
        run('P4L'+str(ch),lambda f,p:locked(f,p,ch),['p4_locked.py'],ch)
