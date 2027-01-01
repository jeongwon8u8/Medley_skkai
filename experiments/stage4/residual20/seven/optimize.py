"""H07 local profiles and V07 fixed-trial seed extension."""
import json,sys,hashlib
import numpy as np
from network import config,fit,write,private
from summary import read
from pathlib import Path
stage=sys.argv[2]
assert stage in ('H07','V07')
def tune(f):
    pred,conf,batches={},{},[]
    for arch in ['conditional','joint']:
        key='tuned_'+arch
        src,v,b,g,p,z=read('N07',f.i)
        k=int(abs(v[:,None]-p[arch].mean(2)).mean(0).argmin())
        base=config(arch,k)
        profiles=[base]+[dict(base,**change) for change in [
            dict(harm=.15,aux=.1,eta=.8),dict(skip=.25,eta=.75,wd=.05),
            dict(depth=2,width=16,drop=.2,init=.02,cosine=1),
            dict(rank=8,ln=1,act='tanh',opt='adam',wd=.001),
            dict(rank=16,width=16,act='gelu',lr=.004,delta=.25,aux=.05),
            dict(opt='sgd',lr=.015,wd=.001,cosine=1,init=.05),
            dict(rank=32,width=16,ln=1,specweight=.25,lr=.006,drop=.1),
            dict(mini=1,lr=.001,cosine=1),dict(mini=1,lr=.001,drop=.2,aux=.1),
            dict(mini=1,lr=.002,act='tanh',opt='adam',wd=.003,depth=2),
            dict(mini=1,lr=.001,skip=.25,harm=.1,eta=.8)]]
        choices=[dict(c,epoch=e) for c in profiles for e in (30,40,50,60)]
        blocks=[]
        if stage=='V07':
            prior,v,b,g,p,z=read('H07',f.i)
            k=int(abs(v[:,None]-p[key].mean(2)).mean(0).argmin())
            assert choices==json.loads(prior['0_config'].item())[key]
            choices=[choices[k]]
            blocks.append(prior[f'{f.j}_{key}'][:,k:k+1])
        for mini in (0,1):
            cs=[c for c in profiles if c['mini']==mini]
            seeds=[7,17,27,37,47]
            if stage=='V07':
                if choices[0]['mini']!=mini:continue
                cs=[profiles[k//4]]
                seeds=[57,67,77,87,97]
            tag=stage+arch+str(mini)
            batches.append([tag,cs,seeds,60])
            q,pred[tag+'_history']=fit(f,cs,seeds,tag)
            if stage=='V07':blocks.append(q[:,:,:,2+k%4])
            else:blocks.append(q[:,:,:,2:].transpose(0,1,3,2).reshape(42,-1,5))
        pred[key]=np.concatenate(blocks,axis=2 if stage=='V07' else 1)
        conf[key]=choices
    pred['batchinfo']=np.frombuffer(json.dumps(batches).encode(),dtype=np.uint8)
    return pred,conf
for i in range(1,6):
    deps=[Path('network.py'),private/f'N07_{i}.npz']
    if stage=='V07':deps.append(private/f'H07_{i}.npz')
    write(stage,i,tune,__file__,dict(stage=stage,dependencies=[hashlib.sha256(p.read_bytes()).hexdigest() for p in deps]))
