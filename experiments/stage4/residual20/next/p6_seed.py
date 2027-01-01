"""Complete the originally specified best direct-loss neural gate using the first three cached fits."""
from p6_objective import *
def extend(f,path):
    r,z,e,k,out=inputs(f);n=len(r);u=scale(e,1.15,.8).mean(1)
    rows=list(read(private/f'P6O_{f.i}_{f.j}')[1]['mae_8']);logs={}
    for seed in range(37,100,10):
        w,h=net(z,r,u,k,configs['mae_8'],seed)
        rows.append(predict(u,k,w,n));logs[str(seed)]=h
    np.savez(path/'history.npz',**logs)
    for m in [5,10]:out['mae_8_'+str(m)]=np.stack(rows[:m])
    return out,configs['mae_8']
if __name__=='__main__':run('P6Seed',extend,['p6_seed.py','p6_objective.py'])
