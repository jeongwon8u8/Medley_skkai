"""Paired diagnostics on cached inner results; never refit models to validation labels."""
from common import *
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from distribution import profile
results=[];probes=[]
x,s=features(20)
for i in range(1,6):
    run,a=read(root/f'A_{i}')
    runC,c=read(root/f'C_{i}')
    cp=root/f'C_{i}'
    for j in range(4):
        f=inner(x,s,i,j);n=f.n;v=y[f.b]-f.anchor[n:]
        for k in [0,1]:
            for key in ['mix','gauss','quantile','laplace']:
                q=a[f'{j}_{key}@{k}'].mean(0)
                p=a[f'{j}_aux_{key}_p@{k}'].mean(0)
                u=a[f'{j}_aux_{key}_dispersion@{k}'].mean(0)
                err=abs(v-q);ix=np.argsort(u)
                results.append(dict(dev=i,inner=j,trial=k,model=key,dispersion_error=spearmanr(u,err).statistic,
                    low=err[ix[:14]].mean(),high=err[ix[-14:]].mean(),brier=((v>0)-p).dot((v>0)-p)/len(v)))
            keys=['multi0','multi0.05','multi0.2','balance','worst','branch']
            spec=runC['settings']['profiles'][k]
            ck=cp/(digest(j,keys,spec,[7,17,27],'plain',sha('distribution.py'))+'.pt')
            weights=T.load(ck,weights_only=True)['p']
            X=T.tensor(np.c_[f.pc[:,:spec['rank']],f.anc,f.anc*f.pc[:,:4]],dtype=T.float32)
            h=X.unsqueeze(0).expand(18,-1,-1)
            for l in range(spec['depth']):
                u=F.gelu(h@weights[2*l]+weights[2*l+1])
                h=u if not l else (h+u)*.70710678
            for b,key in enumerate(keys[:3]):
                pred=[]
                for xx in h[b*3:b*3+3].numpy():
                    Z=std(xx,n)
                    pred.append(Ridge(alpha=10).fit(Z[:n],f.aux[:n]).predict(Z[n:]))
                target=f.aux[n:];r2=1-((np.mean(pred,0)-target)**2).mean(0)/target.var(0)
                probes.append(dict(dev=i,inner=j,trial=k,key=key,ratio=r2[0],alpha=r2[1]))
for name,items,field in [('dispersion',results,'model'),('representation',probes,'key')]:
    d=pd.DataFrame(items)
    d.to_csv(name+'.csv',index=False,float_format='%.7g')
    print(d.groupby(field).mean().round(3).to_string())
