"""Higher clinical kernel weight, fixed 30% blend. Separate matched deletion controls."""
from p4_run import *
def ratio(f,path):
    n=f.n;c=np.c_[f.anc,f.c];e=old(f)
    L=f.x@f.x.T/f.x.shape[1];C=c@c.T/c.shape[1]
    out={}
    for strength in [4,16,64,256]:
        v=L+strength*C
        k=v[n:,:n]@np.linalg.solve(v[:n,:n]+3*np.eye(n),f.r)
        for up in [1,1.15,1.3,1.45]:
            if strength==4 and up<=1.15:continue
            out[f'c{strength}_u{up}']=.7*np.where(e>0,e*up,e)+.3*k
    return out,dict(strength=[4,16,64,256],lam=3)
if __name__=='__main__':run('P4R',ratio,['p4_ratio.py'])
