"""Within each comparison only a scalar post-fit amplitude varies by development set."""
from common import *
items=[];grid=[]
for i in range(1,6):
    cfg,d=read(root/f'E_{i}')
    ref0,base=ref(20,i);v=ref0['v'];g=groups[ref0['idx']];ix=boot(g)
    for name in cfg['settings']['keys']:
        for k,settings in enumerate(cfg['settings']['profiles']):
            preds=np.concatenate([d[f'{j}_{name}@{k}'] for j in range(4)],1)
            trials=[]
            for scale in [.5,.75,1.,1.25]:
                q=preds.mean(0)*scale
                z=dict(dev=i,model=name,profile=k,scale=scale,**metrics(v,q,g,y[ref0['idx']]))
                grid.append(z);trials.append(z)
            best=min(trials,key=lambda z:z['mae'])
            q=preds.mean(0)*best['scale']
            items.append(dict(best,**effect(v,q,base['Expert'].mean(0),ix)))
df=pd.DataFrame(items)
df.to_csv('fixed.csv',index=False,float_format='%.7g')
pd.DataFrame(grid).to_csv('fixed_grid.csv',index=False,float_format='%.7g')
print(df.groupby(['model','profile'])[['mae','direction','balanced','wrong']].mean().sort_values('mae').round(4).to_string())
