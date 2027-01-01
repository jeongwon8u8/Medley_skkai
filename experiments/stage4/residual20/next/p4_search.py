from p4_adapter import *
from sklearn.neural_network import MLPRegressor
from sklearn.neural_network import MLPClassifier
configs={}
for i,(w,d,rank,act,norm,drop,lr,wd,opt) in enumerate([
 (8,1,8,'ReLU',None,0,.01,.1,'Adam'),
 (16,2,16,'GELU','LayerNorm',.2,.003,.01,'AdamW'),
 (32,1,32,'SiLU',None,.1,.006,.03,'AdamW'),
 (64,3,64,'LeakyReLU','BatchNorm1d',.3,.001,.001,'Adam'),
 (128,4,125,'GELU','LayerNorm',.4,.00001,.000001,'SGD'),
 (16,1,32,'GELU',None,.2,.002,.05,'AdamW'),
 (32,2,64,'GELU',None,.1,.005,.05,'AdamW')]):
    configs['net'+str(i)]=dict(mode='conditional',width=w,depth=d,rank=rank,act=act,norm=norm,drop=drop,
        lr=lr,wd=wd,opt=opt,zero=i%2==0,skip=i!=3,sign=[.2,.5,1][i%3],bottle=[4,8,16][i%3],stop=True)
def search(f,path):
    out,cfg=train(f,path,configs)
    e=old(f);n=f.n
    def get(stage,key):return read(private/f'{stage}_{f.i}_{f.j}')[1][key].mean(0)
    for k,v in list(out.items()):out[k+'_mix']=.85*e.mean(0)+.15*v
    for up in [.85,1,1.15]:
        for dn in [.75,1,1.25,1.5]:
            if up!=1 or dn!=1:out[f'scale_{up}_{dn}']=np.where(e>0,e*up,e*dn)
    for k in ['K_add3','action500_0.5','cascade300','cascade3000','leadConn','region2']:
        v=get('P25_27' if k in ['leadConn','region2'] else 'P30_32',k)
        for w in [.05,.15,.3]:
            out[f'{k}_{w}']=(1-w)*e+w*v
    pred,r,ridge=nested(f);q=pred.mean(1);a=e.mean(0)
    z=std(np.c_[np.r_[y[f.a]-r,f.anchor[n:]],np.r_[q,a],abs(np.r_[q,a]),np.r_[ridge,Ridge(1e4).fit(f.x[:n],f.r).predict(f.x[n:])],f.pc[:,:8],f.aux],n)
    from sklearn.linear_model import LogisticRegression
    cal=LogisticRegression(C=.1).fit(q[:,None],r>0).predict_proba(a[:,None])[:,1]
    out['calibration']=.8*e+.2*(2*cal-1)
    for task in ['cascade','classifier']:
        nets=[];preds=[]
        for seed in (7,17,27):
            args=dict(hidden_layer_sizes=(8,),learning_rate_init=.01,max_iter=1600,activation='tanh',alpha=6,random_state=seed,tol=.001,n_iter_no_change=12)
            if task=='cascade':
                net=MLPRegressor(**args).fit(z[:n],r-q);preds.append(a+.1*net.predict(z[n:]))
            else:
                net=MLPClassifier(**args).fit(f.pc[:n,:16],f.r>0);preds.append(2*net.predict_proba(f.pc[n:,:16])[:,1]-1)
            nets.append(net.n_iter_)
        cfg[task]=nets;out['retry_'+task]=np.stack(preds)
    return out,cfg
if __name__=='__main__':run('P4E',search,['p4_search.py','p4_adapter.py'])
