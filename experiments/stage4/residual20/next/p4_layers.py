"""Extract frozen layers from local LEAD package. No labels or old training inputs."""
from p4_diag import *
import io,tarfile,types
sys.path.insert(0,str(private/'deps'))
import mne
T.set_num_threads(6)
def montage(names,kind):
    pos=mne.channels.make_standard_montage(kind).get_positions()['ch_pos']
    pos={k.lower():v for k,v in pos.items()}
    return np.array([pos[k.lower()] for k in names],dtype='f')
def disabled(*args,**kwargs):raise RuntimeError('Augmentation disabled')
def setup():
    dst=private/'encoder';dst.mkdir(exist_ok=True)
    files=['models/LEAD.py','layers/LEAD_EncDec.py','layers/Embed.py','layers/SelfAttention_Family.py','layers/Activation_Family.py','utils/masking.py']
    if not (dst/'ready').exists():
        class Reader:
            def __init__(self):
                self.it=iter(sorted(P.glob('medley-existing.part-*')))
                self.f=next(self.it).open('rb')
            def read(self,n):
                b=self.f.read(n)
                if b:return b
                p=next(self.it,None)
                if not p:return b''
                self.f=p.open('rb')
                return self.f.read(n)
        with tarfile.open(fileobj=Reader(),mode='r|gz') as t:
            for a in t:
                for k in files+['lead.pth']:
                    if a.name.endswith('/source/'+('LEAD/' if k!='lead.pth' else '')+k):
                        (dst/k).parent.mkdir(exist_ok=True)
                        (dst/k).write_bytes(t.extractfile(a).read())
        assert all((dst/k).is_file() for k in files)
        (dst/'ready').touch()
    assert sha(dst/'lead.pth')==json.loads(zipfile.ZipFile(P/'LEAD_features_comparison_private.zip').read('FEATURE_MANIFEST.json'))['checkpoint_sha256']
    sys.path.insert(0,str(dst))
    for mod,name,fn in [('layers.Augmentation','get_augmentation',lambda *_:T.nn.Identity()),('data_provider.uea','bandpass_filter_func',disabled),('utils.tools','get_eeg_coords_from_montage',montage)]:
        sys.modules[mod]=types.ModuleType(mod);setattr(sys.modules[mod],name,fn)
    from models.LEAD import Model
    net=Model(SimpleNamespace(task_name='pretrain',output_attention=False,patch_len=50,stride=50,enc_in=20,d_model=128,n_heads=8,d_ff=256,
        e_layers=12,dropout=.1,activation='gelu',num_class=2,contrastive_token_ratio=1.,augmentations='none',channel_names_by_id={0:channels},
        montage_by_id={0:'standard_1005'},use_sampling_embedding=True,sampling_rate_to_id={200:0,100:1,50:2},temporal_pos_type='learnable',
        channel_pos_type='3D',max_patch_positions=1024,max_channel_positions=368))
    missing,unexpected=net.load_state_dict(T.load(dst/'lead.pth',map_location='cpu',weights_only=True),strict=False)
    assert not [k for k in missing if k.startswith(('encoder.','enc_embedding.'))],missing
    return net.eval().requires_grad_(False)
@T.inference_mode()
def extract():
    net=setup();buf={};x,_=features(20)
    for j in [2,5,9]:
        def hook(m,args,out,j=j):buf[j]=F.gelu(net._last_token_per_channel(out[0],20,8)).flatten(1)
        net.encoder.attn_layers[j].register_forward_hook(hook)
    raw=b''.join(x.read_bytes() for x in sorted(P.glob('EEG_Dataset_v3.zip.00?')))
    assert hashlib.sha256(raw).hexdigest()=='973563e61c6aac3ef31c12bec42e7c5c0c307644415d9947fcd9efd16df44701'
    z=zipfile.ZipFile(io.BytesIO(raw));get=lambda k:z.read('EEG_Dataset/'+k)
    for row in rows(get('manifests/preprocessed_eeg_manifest.csv')):
        i=ids.index(row['subject_uid']);path=private/f'layer{i}';path.mkdir(exist_ok=True)
        if not (path/'run.json').exists():
            a=np.load(io.BytesIO(get(row['processed_eeg_path'])))['windows'][:,:,:800]
            a=a.reshape(-1,20,2,400).transpose(0,2,1,3).reshape(-1,20,400)
            v=T.Tensor(((a-a.mean(-1,keepdims=True))/np.maximum(a.std(-1,keepdims=True),1e-30)).transpose(0,2,1).copy())
            lid=T.zeros(len(v),4);lid[:,2]=200
            h,*_=net._encode_full(v,lid,apply_augmentation=False)
            seg=F.gelu(net._last_token_per_channel(h,20,8)).flatten(1).numpy()
            delta=abs(seg.mean(0,dtype=float)-x[i]).max()
            if i%20==0:print(i,delta,flush=True)
            assert delta<.001,delta
            commit(path,dict(seg=seg,early=buf[2].mean(0).numpy(),middle=buf[5].mean(0).numpy(),late=buf[9].mean(0).numpy()),dict(sig=sha(__file__),delta=delta))
        m,_=read(path);assert m['sig']==sha(__file__)
if __name__=='__main__':extract()
