"""Audit restored private fold bundles and export aggregate trial histories."""
import json,hashlib,zipfile,sys
import numpy as np
import pandas as pd
from study import private
from summary import read
stage=sys.argv[2]
trials=[]
for i in range(1,6):
    filename=f'{stage}_{i}.zip'
    restored=private/'restored01'/filename
    assert restored.read_bytes()==(private/filename).read_bytes()
    with zipfile.ZipFile(restored) as backup:
        manifest=json.loads(backup.read('sha256.json'))
        for name,h in manifest.items():
            assert hashlib.sha256(backup.read(name)).hexdigest()==h
            assert hashlib.sha256((private/name).read_bytes()).hexdigest()==h
    d,v,b,g,p,z=read(stage,i)
    configs=json.loads(d['0_config'].item())
    for j in range(4):
        assert configs==json.loads(d[f'{j}_config'].item())
        for key in configs:
            q=d[f'{j}_{key}']
            assert q.shape==(42,len(configs[key]),dict(N20=3,H20=5,V20=10)[stage])
            mae=abs(q-d[f'{j}_v'][:,None,None]).mean(0)
            for k,c in enumerate(configs[key]):
                for s,err in enumerate(mae[k]):
                    trials.append(dict(dev=i,inner=j,model=key,trial=k,seed=7+10*s,
                        mae=err,config=json.dumps(c,sort_keys=True,separators=(',',':'))))
    print(stage,i,len(manifest),round(d['seconds'].item(),2),'verified')
df=pd.DataFrame(trials)
settings=df[['dev','model','trial','config']].drop_duplicates()
settings.to_csv(stage+'_configs.csv',index=False)
df.drop(columns='config').to_csv(stage+'_trials.csv',index=False,float_format='%.7g')
