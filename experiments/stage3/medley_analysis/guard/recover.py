"""Read back a fresh Drive download. Never launch workers from a partial restore."""
import hashlib
import io
import json
import sys
import zipfile
from pathlib import Path
import numpy as np

def verify(root):
    config = hashlib.sha256(Path('config.json').read_bytes()+Path('worker.py').read_bytes()).hexdigest()
    with zipfile.ZipFile(root/'resume_verified01.zip') as z:
        assert z.testzip() is None
        order=np.load(io.BytesIO(z.read('local_order.npy')),allow_pickle=False)
        assert sorted(order)==list(range(210))
        data=np.load(root/'transfer.npz',allow_pickle=False)
        assert set(data.files)=={'X','S','B','role','y'}
        assert data['X'].shape==(210,2560)
        seen=[]
        seconds=0.
        errors=[]
        for k in range(1,6):
            name=f'fold{k}.json'
            meta=json.loads(z.read(name))
            assert (meta['fold'],meta['seed'],meta['status'],meta['key'])==(k,7,'Backed Up',config)
            blob=(root/f'fold{k}.npz').read_bytes()
            assert hashlib.sha256(blob).hexdigest()==meta['sha']
            f=np.load(io.BytesIO(blob),allow_pickle=False)
            assert all(np.isfinite(f[x]).all() for x in f.files)
            idx=f['index']
            assert np.array_equal(idx,np.flatnonzero(data['role'][k-1]==2))
            assert len(idx)==42 and np.allclose(f['clinical'],data['B'][k-1,idx])
            errors.extend(abs(data['y'][idx]-f['residual']))
            seconds+=float(f['seconds'])
            seen.extend(idx)
            (root/name).write_bytes(z.read(name))
        assert sorted(seen)==list(range(210))
        assert abs(np.mean(errors)-2.3766056)<1e-6
        print("5 verified, 0 pending, 210 unique, MAE",np.mean(errors),"seconds",seconds)

if __name__=='__main__':
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    verify(Path(sys.argv[1]))
