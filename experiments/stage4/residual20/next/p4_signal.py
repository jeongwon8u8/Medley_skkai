"""Local v3 only. Non-overlapping FFT observations within each supplied window."""
from p4_diag import *
import io
def extract():
    path=private/'signal';path.mkdir(exist_ok=True)
    if (path/'run.json').exists():read(path);return
    raw=b''.join(x.read_bytes() for x in sorted(P.glob('EEG_Dataset_v3.zip.00?')))
    assert hashlib.sha256(raw).hexdigest()=='973563e61c6aac3ef31c12bec42e7c5c0c307644415d9947fcd9efd16df44701'
    z=zipfile.ZipFile(io.BytesIO(raw))
    get=lambda k:z.read('EEG_Dataset/'+k)
    assert json.loads(get('config/channel_config.json').decode('utf-8-sig'))['canonical_channel_order']==channels
    data={};edges=np.triu_indices(20,1)
    for row in rows(get('manifests/preprocessed_eeg_manifest.csv')):
        b=get(row['processed_eeg_path']);assert hashlib.sha256(b).hexdigest()==row['checksum']
        a=np.load(io.BytesIO(b))['windows'].astype(float)
        assert a.shape[1:]==(20,1000)
        i=ids.index(row['subject_uid'])
        ft=np.fft.rfft((a-a.mean(-1,keepdims=True))*np.hanning(1000),axis=-1)
        bands=[]
        for low,high in [(1,4),(4,8),(8,13),(13,30)]:
            v=ft[:,:,low*5:high*5];power=abs(v)**2
            bands.append(power.mean(2))
            cs=np.einsum('wcf,wdf->fcd',v,v.conj())/len(v)
            p=power.mean(0).T
            coh=(abs(cs)**2/(p[:,:,None]*p[:,None,:]+1e-32)).mean(0)
            u=v/(abs(v)+1e-30)
            plv=abs(np.einsum('wcf,wdf->fcd',u,u.conj())/len(v)).mean(0)
            data[f'c{i}_{low}']=coh[edges];data[f'p{i}_{low}']=plv[edges]
        data[f'w{i}']=np.log(np.stack(bands,-1)+1e-30)
    sizes=[len(data[f'w{i}']) for i in range(210)]
    print(min(sizes),np.median(sizes),max(sizes))
    assert min(sizes)>1
    commit(path,data,dict(sig=sha(__file__)))
if __name__=='__main__':extract()
