"""V00 and B0. Only aggregate statistics leave the private directory."""
import csv,io,json,tarfile,zipfile,hashlib,sys
from pathlib import Path
import numpy as np
P=Path(sys.argv[1])
def rows(b): return list(csv.DictReader(io.StringIO(b.decode('utf-8-sig'))))
def sha(b): return hashlib.sha256(b).hexdigest()
def load(c):
    z=zipfile.ZipFile(P/'LEAD_features_comparison_private.zip')
    m=json.loads(z.read('FEATURE_MANIFEST.json'))
    pkg=json.loads((P/'PACKAGE_MANIFEST_v3.json').read_bytes())
    assert pkg['version']=='main_pd_210_v3_raw'
    info=pkg['archives']['EEG_Dataset_v3.zip']
    assert info['sha256']=='973563e61c6aac3ef31c12bec42e7c5c0c307644415d9947fcd9efd16df44701'
    hashes=info['files_sha256']
    assert hashes['EEG_Dataset/manifests/preprocessed_eeg_manifest.csv']==m['source_archives']['v3']
    key='fast_features/v3/lead_'+('common_20' if c==20 else 'leapd_7')+'/features_all.npz'
    raw=z.read(key)
    assert sha(raw)==m['files'][key]['sha256']
    d=np.load(io.BytesIO(raw))
    assert d['channels'].tolist()==m['files'][key]['channels']
    ids=d['uids'].tolist()
    X=d['features'].astype(float)
    assert X.shape==(210,128*c) and len(set(ids))==210 and np.isfinite(X).all()
    old=zipfile.ZipFile(Path.home()/'Downloads/EEG_Dataset.zip')
    def verified(f):
        k='EEG_Dataset/'+f
        b=old.read(k)
        assert sha(b)==hashes[k]
        return b
    labels={r['subject_uid']:float(r['moca_total']) for r in rows(verified('labels/targets.csv'))}
    assert set(labels)==set(ids)
    y=np.array([labels[u] for u in ids])
    folds=[]
    for i in range(1,6):
        j=json.loads(verified(f'splits/fold_{i}.json'))
        a,b,h=[np.array([ids.index(u) for u in j[k]]) for k in ['train','val','test']]
        assert (len(a),len(b),len(h))==(134,34,42) and len(set(np.r_[a,b,h]))==210
        folds.append((a,b,h))
    assert len(set(np.concatenate([f[2] for f in folds])))==210
    return X,ids,y,folds

def grid(x,r,z,alphas):
    l,U=np.linalg.eigh(x@x.T)
    return ((z@x.T@U)*(U.T@(r-r.mean())) ) @ (1/(np.maximum(l,0)[:,None]+alphas))+r.mean()
