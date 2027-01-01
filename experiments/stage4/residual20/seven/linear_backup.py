"""Package all seven-channel linear and earlier model caches without raw EEG."""
import numpy as np,hashlib,zipfile,sys,os,json
from pathlib import Path
root=Path(sys.argv[1])
for i in range(1,6):
    src=root/'res07'/f'L07_{i}.npz'
    if not src.exists():continue
    dst=src.with_suffix('.zip')
    if not dst.exists():
        assert np.load(src)['status'].item()=='Completed'
        files=[src,root/'neural07'/f'configs{i}.json']+[root/stage/f'o{i}_i{j}.npz' for stage in ('inner07','refine07','neural07') for j in range(4)]
        with zipfile.ZipFile(dst.with_suffix('.tmp'),'w',zipfile.ZIP_DEFLATED) as z:
            for f in files:z.write(f,f.relative_to(root).as_posix())
            z.writestr('sha256.json',json.dumps({f.relative_to(root).as_posix():hashlib.sha256(f.read_bytes()).hexdigest() for f in files}))
        os.replace(dst.with_suffix('.tmp'),dst)
    if '--verify' in sys.argv:
        assert dst.read_bytes()==(dst.parent/'restored01'/dst.name).read_bytes()
        with zipfile.ZipFile(dst) as z:
            for k,h in json.loads(z.read('sha256.json')).items():
                assert hashlib.sha256(z.read(k)).hexdigest()==h==hashlib.sha256((root/k).read_bytes()).hexdigest()
    print(dst.name,dst.stat().st_size)
