"""Frozen representative objectives. No channel-specific tuning."""
from p6_objective import *
def representative(f,path,ch):
    r,z,e,k,out=inputs(f,ch);n=len(r);u=scale(e,1.15,.8).mean(1)
    t,d=target(r,u,k)
    for key,sub in [('direct',z),('noDirectClinical',z[:,5:])]:
        w,h=net(sub,r,u,k,configs['mae_0'],7)
        out[key]=predict(u,k,w,n)
    w=Ridge(100).fit(z[:n],t,sample_weight=d.clip(0,4)).predict(z[n:]).clip(0,1)
    out['ratio']=predict(u,k,w,n)
    return out,dict(ch=ch,ratio_alpha=100,eps=.05,objective=configs['mae_0'])
if __name__=='__main__':run('P6Seven',lambda f,p:representative(f,p,7),['p6_transfer.py','p6_objective.py'],7)
