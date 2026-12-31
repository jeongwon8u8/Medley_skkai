"""Trusted controller only. No raw EEG, demographics, cohort or keys in transfer.npz."""
import io
import json
import secrets
import tarfile
import zipfile
from pathlib import Path
import numpy as np
from scipy.signal import welch
from baseline import P, load, rows, sha

X,ids,y,folds=load(20)
out=P/'analysis01'
out.mkdir(exist_ok=False)
raw=b''.join(x.read_bytes() for x in sorted(P.glob("EEG_Dataset_v3.zip.00?")))
assert sha(raw)=='973563e61c6aac3ef31c12bec42e7c5c0c307644415d9947fcd9efd16df44701'
z=zipfile.ZipFile(io.BytesIO(raw))
def read(name):
    return z.read("EEG_Dataset/"+name)
order=json.loads(read("config/channel_config.json").decode('utf-8-sig'))["canonical_channel_order"]
lead=zipfile.ZipFile(P/'LEAD_features_comparison_private.zip')
assert order==json.loads(lead.read('FEATURE_MANIFEST.json'))['files']['fast_features/v3/lead_common_20/features_all.npz']['channels']
S=np.zeros((210,20,12))
for r in rows(read("manifests/preprocessed_eeg_manifest.csv")):
    blob=read(r["processed_eeg_path"])
    assert sha(blob)==r["checksum"]
    a=np.load(io.BytesIO(blob),allow_pickle=False)["windows"].astype(float)*100
    assert a.shape[1:]==(20,1000)
    f,p=welch(a,200,window="hann",nperseg=400,noverlap=200,axis=-1)
    keep=(f>=1)&(f<=40)
    f=f[keep]
    p=np.median(p,axis=0)[:,keep]*.5
    ab=np.stack([p[:,(f>=l)&(f<h)].sum(1) for l,h in [(1,4),(4,8),(8,13),(13,30)]],1)
    norm=p/p.sum(1,keepdims=True)
    delta,theta,alpha,beta=ab.T
    ia=(f>=8)&(f<=13)
    S[ids.index(r['subject_uid'])]=np.c_[ab,ab/p.sum(1,keepdims=True),theta/alpha,
        (delta+theta)/(alpha+beta),f[ia][norm[:,ia].argmax(1)],
        -(norm*np.log(norm+1e-30)).sum(1)/np.log(len(f))]
assert np.isfinite(S).all() and (S[:,:,:4]>0).all()
cf=rows(next(P.glob('*crossfit*csv')).read_bytes())
t=tarfile.open(next(P.glob('novel_cpu*')))
role=np.zeros((5,210),dtype=int)
B=np.zeros_like(role,dtype=float)
for i,(a,b,h) in enumerate(folds,1):
    tr={r['subject_uid']:float(r['pred_clinical_only']) for r in cf if int(r['fold_id'])==i}
    rr=rows(t.extractfile(f'trial01/fold{i}/seed7/predictions_private.csv').read())
    val={r['uid']:float(r['base']) for r in rr}
    assert set(tr)=={ids[k] for k in a} and set(val)=={ids[k] for k in np.r_[b,h]}
    B[i-1]=[tr.get(k,val.get(k)) for k in ids]
    role[i-1,b]=1
    role[i-1,h]=2
idx=np.random.default_rng(secrets.randbits(128)).permutation(210)
np.save(out/'local_order.npy',idx)
np.savez_compressed(out/'transfer.npz',X=X[idx].astype('f'),S=S[idx],y=y[idx],role=role[:,idx],B=B[:,idx])
print("Verified v3, transfer fields only",np.load(out/'transfer.npz').files)
