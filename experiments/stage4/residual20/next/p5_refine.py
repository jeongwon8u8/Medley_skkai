"""Focused scaling and gate regularization on the grouped kernel."""
from p5_tune import *
def calibrated_gate(z,r,e,k,up,down,alpha,offset=0.,mult=1.,cols=None):
    u=scale(e,up,down)
    n=len(r)
    w=(learn(z if cols is None else z[:,cols],r,u.mean(1),k,alpha)+offset).clip(0,1)
    return mult*((1-w)*u[n:].T+w*k[n:]),w
def fine(f,path):
    d,r,z,a=design(f);k=a['group'];n=f.n;out={};cfg={};logs={}
    for up,down in [(1.15,.8),(1,.8),(1.05,.65),(1.2,.65),(.9,.9),(1.,1.)]:
        for offset in [-.06,0.,.06]:
            key=f'u{up}_d{down}_b{offset}'
            q,g=calibrated_gate(z,r,d['raw'],k,up,down,200,offset)
            out[key]=q;cfg[key]=[up,down,200,offset,1]
            if offset>=0:
                out[key+'_shrink']=.9*q;cfg[key+'_shrink']=[up,down,200,offset,.9]
    for alpha in [50,100,500,1000]:
        key=f'penalty{alpha}'
        out[key],_=calibrated_gate(z,r,d['raw'],k,1.15,.8,alpha)
        cfg[key]=[1.15,.8,alpha,0.,1.]
    prior=read(private/f'P5T_{f.i}_{f.j}')[1]['neural0']
    predictions=list(prior)
    for seed in range(37,100,10):
        g,h=gate(z,r,a['up'],k,seed,width=4,lr=.003,drop=.2,wd=.1,penalty=.4,prior=.45)
        predictions.append((1-g)*a['up'][n:]+g*k[n:]);logs[str(seed)]=h
    out['neural5']=np.stack(predictions[:5]);out['neural10']=np.stack(predictions)
    np.savez(path/'history.npz',**logs)
    return out,cfg
if __name__=='__main__':run('P5R',fine,['p5_refine.py','p5_tune.py','p5_gate.py'])
