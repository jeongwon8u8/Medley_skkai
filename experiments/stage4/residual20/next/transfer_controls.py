"""Training inputs for motor sensitivity. Do not score targets or select models here."""
from common import *
from sklearn.model_selection import KFold
from sklearn.linear_model import Ridge
from focused_fit import fit as expert_fit
import joint_eval as joint
T.set_num_threads(1)
def verified(path):
    m=json.loads((path/'run.json').read_text())
    assert sha(path/'predictions.npz')==m['hashes']['predictions.npz']
    return np.load(path/'predictions.npz')
def old(source,i=None):
    k='clinical_'+source if i is None else f'{source}_20_{i}_'
    return verified(P/'focus_v3'/(k+'b6cad162'))
def motor_free(a,b,path):
    # Original anchor recipe with both motor inputs masked. The same random seed and 4 partitions.
    out=np.zeros(len(y))
    parts=[(a[t],a[v]) for t,v in KFold(4,shuffle=True,random_state=42).split(a)]+[(a,b)]
    for j,(tr,te) in enumerate(parts):
        dest=path/f'clinical{j}.pt';n=len(tr)
        x=T.tensor(clinical(tr,np.r_[tr,te],True,True),dtype=T.float32)
        t=T.tensor(y[tr]-y[tr].mean(),dtype=T.float32)
        T.manual_seed(7);params=[]
        for m,k in [(4,16),(16,8),(8,1)]:
            for shape in [(10,m,k),(10,1,k)]:
                params.append(T.nn.Parameter(T.empty(shape).uniform_(-m**-.5,m**-.5)))
        def forward(x):
            w,d,u,e,v,h=params
            return (F.gelu(F.gelu(x@w+d)@u+e)@v+h).squeeze(-1)
        opt=T.optim.AdamW(params,lr=.01,weight_decay=.01);hist=[]
        if dest.exists():
            state=T.load(dest,weights_only=True)
            for p,w in zip(params,state['p']):p.data.copy_(w)
            opt.load_state_dict(state['opt']);hist=state['hist']
        for epoch in range(len(hist),80):
            opt.zero_grad();loss=((forward(x[:n])-t)**2).mean(1)
            loss.sum().backward();opt.step();hist.append(loss.detach())
            T.save(dict(p=[p.detach() for p in params],opt=opt.state_dict(),hist=hist),dest.with_suffix('.tmp'))
            os.replace(dest.with_suffix('.tmp'),dest)
        out[te]=forward(x[n:]).detach().numpy().mean(0)+y[tr].mean()
    return out
def original(f,path,i):
    f.pc0=f.pc
    row=pd.read_csv('../focus_lock.csv').query('ch==20 and dev==@i').iloc[0]
    c=json.loads(row.config);j=json.loads(row.joint);ep=j.pop('epoch')
    assert not c['confidence'] and not j['skip'] and not j['mini']
    f.spec=np.c_[f.z,std(S[f.u,:,8],f.n)]
    f.v=np.zeros(len(f.b));f.m=np.zeros(f.n);f.mv=np.zeros(len(f.b))
    f.scale=max(.1,1.4826*np.median(abs(f.r-np.median(f.r))))
    joint.private=path
    qj=joint.fit(f,[j],list(range(7,100,10)),'motor_free')[0][:,0,:,ep//10-1].T
    head,mode,adj=row.expert.split('_')
    assert mode=='base' and adj in ['down75','joint25','joint50']
    q=np.concatenate([expert_fit(f,np.zeros((f.n,1)),c,list(range(k,k+50,10)),path/f'expert{i}_{k}.pt') for k in [7,57]])[:,:,0]
    if adj=='down75':q=np.where(q<0,.75*q,q)
    else:
        w=float(adj[5:])/100;q=(1-w)*q+w*qj
    return q,qj
def run(source):
    x,s=features(20);path=root/('masked_'+source);path.mkdir(exist_ok=True)
    sig=digest(sha(__file__),sha('../focus_lock.csv'))
    if (path/'run.json').exists():
        assert read(path)[0]['sig']==sig
        return
    a=np.flatnonzero(groups==source);b=np.flatnonzero(groups!=source)
    base=motor_free(a,b,path)
    arr=dict(anchor=base,idx=b)
    for i in range(1,6):
        f=build(x,s,a,b,base[np.r_[a,b]],i,0,True,True)
        arr[f'expert{i}'],arr[f'joint{i}']=original(f,path,i)
        print(source,i,flush=True)
    commit(path,arr,dict(sig=sig,training=len(a),target=len(b)))
if __name__=='__main__':
    for source in ['pd_eeg','iowa']:run(source)
