"""Nested 7ch inputs for the frozen linear gate. No architecture search."""
from p5_gate import *
from transfer_controls import expert_fit,joint
from scipy.special import logit
from p4_repr import prepare
def get_conn(ch):
    edges=np.array(np.triu_indices(20,1)).T
    keep=np.isin(edges,[14,17,18,19,16,13,5]).all(1) if ch==7 else np.ones(len(edges),bool)
    return np.column_stack([v[:,keep] for v in prepare()[1].values()])
def expert7(g,p):
    row=pd.read_csv('../focus_lock.csv').query('ch==7 and dev==@g.i').iloc[0]
    c=json.loads(row.config);j=json.loads(row.joint);ep=j.pop('epoch')
    _,mode,adj=row.expert.split('_')
    if mode=='balanced':c['balance']=1
    if mode=='asym':c['asym']=1
    assert not c['confidence'] and not j['skip']
    g.pc0=g.pc;g.spec=np.c_[g.z,std(s[g.u,:,8],g.n)]
    g.v=np.zeros(len(g.b));g.m=np.zeros(g.n);g.mv=np.zeros(len(g.b))
    g.scale=max(.1,1.4826*np.median(abs(g.r-np.median(g.r))))
    vals=np.concatenate([expert_fit(g,np.zeros((g.n,1)),c,list(range(k,k+50,10)),p/f'net{k}.pt') for k in [7,57]])
    e,pr=vals[:,:,0],vals[:,:,1]
    if adj.startswith('joint'):
        joint.private=p
        w=float(adj[5:])/100
        e=(1-w)*e+w*joint.fit(g,[j],list(range(7,100,10)),'seven')[0][:,0,:,ep//10-1].T
    elif adj=='up75':e=np.where(e>0,.75*e,e)
    elif adj=='cut53':e=e+2*(expit(logit(pr.clip(1e-6,1-1e-6))-logit(.53))-pr)
    else:raise ValueError(adj)
    return e
def values(f,e,spread):
    n=f.n;v=gram(f.x)+256*gram(np.c_[f.anc,f.c]);k=solve(v,f.r)[n:]
    grp=v-256/5*np.outer(f.c[:,-1],f.c[:,-1])+.1*gram(f.z)+gram(std(conn[f.u],n))
    q=e.mean(0);ee=Ridge(1e4).fit(f.x[:n],y[f.a]).predict(f.x[n:])-f.anchor[n:]
    return dict(raw=e.T,base=f.anchor[n:],group=solve(grp,f.r)[n:],
        z=np.c_[f.c[n:],f.anchor[n:],q,k,abs(q-k),q*k,(e>0).mean(0),spread,f.aux[n:],ee,np.linalg.norm(f.x[n:],axis=1),e.std(0)])
def build7(f):
    folder=private/f'P5seven_{f.i}_{f.j}';folder.mkdir(exist_ok=True)
    if (folder/'run.json').exists():
        m,_=read(folder);assert m['sig']==sha(__file__);return
    dest={}
    for h,(tr,va) in enumerate(KFold(4,shuffle=True,random_state=42).split(f.a)):
        p=folder/str(h);p.mkdir(exist_ok=True)
        a,b=f.a[tr],f.a[va]
        if not (p/'run.json').exists():
            val=anchors(a,b)
            g=build(x,s,a,b,np.r_[votes(a).mean(0),val.mean(0)],f.i,f.j)
            commit(p,values(g,expert7(g,p),val.std(0)),dict(sig=sha(__file__)))
        m,d=read(p);assert m['sig']==sha(__file__)
        for k in d.files:
            if k not in dest:dest[k]=np.empty((len(f.u),*d[k].shape[1:]))
            dest[k][va]=d[k]
    data,arr=ref(7,f.i);sl=slice(42*f.j,42*f.j+42)
    assert np.array_equal(data['idx'][sl],f.b)
    for key,v in values(f,arr['Expert'][:,sl],cache('inner01',f.i,f.j)['spread']).items():dest[key][f.n:]=v
    commit(folder,dest,dict(sig=sha(__file__)))
if __name__=='__main__':
    conn=get_conn(7);x,s=features(7)
    for i in range(1,6):
        for j in range(4):build7(inner(x,s,i,j))
        print(i,flush=True)
