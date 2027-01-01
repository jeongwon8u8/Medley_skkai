"""Pack one completed experiment fold for private backup, including model state."""
import json,zipfile,sys,hashlib,os
from pathlib import Path
import numpy as np
root=Path(sys.argv[1])/'res07'
stage=sys.argv[2]
for i in range(1,6):
    src=root/f'{stage}_{i}.npz'
    if not src.exists():continue
    dst=src.with_suffix('.zip')
    if dst.exists():continue
    data=np.load(src)
    assert data['status'].item()=='Completed'
    files=[src]
    for j in range(4):
        cfg=json.loads(data[f'{j}_config'].item())
        if stage=='N07':
            batches=[('N07',sum(cfg.values(),[]),[7,17,27],60)]
        else:
            batches=json.loads(data[f'{j}_batchinfo'].tobytes())
        for tag,configs,seeds,epochs in batches:
            h=hashlib.sha256(json.dumps([configs,seeds,epochs,tag,i,j,hashlib.sha256(Path('network.py').read_bytes()).hexdigest()]).encode()).hexdigest()
            files.append(root/(h+'.pt'))
    with zipfile.ZipFile(dst.with_suffix('.tmp'),'w',zipfile.ZIP_DEFLATED,compresslevel=1) as z:
        for f in files:z.write(f,f.name)
        z.writestr('sha256.json',json.dumps({f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in files}))
    os.replace(dst.with_suffix('.tmp'),dst)
    print(dst.name,len(files),dst.stat().st_size)

