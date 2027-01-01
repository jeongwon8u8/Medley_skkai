"""Follow up the 30% additive-kernel finding. No cohort or hard label in prediction."""
from p4_run import *
def refine(f,path):
    n=f.n;c=np.c_[f.anc,f.c];e=old(f)
    L=f.x@f.x.T/f.x.shape[1];C=c@c.T/c.shape[1]
    out={};cfg={}
    for label,v,lam in [('strong',L+C,1),('weak',L+C,8),('lowC',L+.25*C,3),('highC',L+4*C,3),
                        ('anchor',L+f.anc@f.anc.T,3),('noAnchor',L+f.c@f.c.T/4,3),('original',L+C,3)]:
        k=v[n:,:n]@np.linalg.solve(v[:n,:n]+lam*np.eye(n),f.r)
        for weight in [.2,.3]:
            for up in [1,1.15]:
                if label=='original' and weight==.3 and up==1:continue
                key=f'{label}_{weight}_{up}'
                out[key]=(1-weight)*np.where(e>0,e*up,e)+weight*k
                cfg[key]=[lam,weight,up]
    return out,cfg
if __name__=='__main__':run('P4K',refine,['p4_kernel.py'])
