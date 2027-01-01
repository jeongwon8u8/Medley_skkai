"""v3 only. Tune within each outer training set, without using outer predictions."""
from study import *
from dscore import metrics
from types import SimpleNamespace
from focused_fit import fit
import pandas as pd
from scipy.special import logit
root=P/'focus_v3'
root.mkdir(exist_ok=True)
signature=hashlib.sha256(b''.join(Path(p).read_bytes() for p in ['focus.py','focused_fit.py'])).hexdigest()
# Checkpoints from 141d8dc, only JSON metadata serialization changed.
training_signature='fc07e2428e45844159689b574a5ce511bcecae228417fa16830f3493e2e1c839'
losses=['base','balanced','weighted','asym']
adjust=['base','up75','down75','down125','continuous','ridge25','joint25','joint50','temp08','temp13','cut47','cut53','cut56']
def features(ch):
    x,u,yy,ff=load(ch)
    assert u==ids and np.array_equal(yy,y)
    return x,S if ch==20 else S[:,[14,17,18,19,16,13,5]]
def split(x,s,a,b,r,anchor,i,j):
    ab=np.r_[a,b];n=len(a)
    xx=std(x[ab],n)
    pc=std(xx@np.linalg.svd(xx[:n],full_matrices=False)[2][:64].T,n)
    z=std(s[ab].mean(1),n)
    return SimpleNamespace(i=i,j=j,n=n,x=xx,pc0=pc,r=r,anchor=anchor[ab],z=z,
        spec=np.c_[z,std(s[ab,:,8],n)],anc=std(anchor[ab,None],n),pc=pc[:,:32])
def train(f,c,mode,folder):
    assert not c['confidence']
    c=dict(c)
    if mode=='balanced':c['balance']=1
    if mode=='weighted':c.update(weighted=1,balance=0)
    if mode=='asym':c.update(asym=1)
    h=hashlib.sha256((json.dumps(c,sort_keys=True)+training_signature+str(f.j)).encode()).hexdigest()
    return np.concatenate([fit(f,np.zeros((f.n,1)),c,list(range(k,k+50,10)),folder/f'{h}_{k}.pt') for k in [7,57]])
def apply(q,p,adj,ridge,joint):
    if adj=='up75':q=np.where(q>0,.75*q,q)
    if adj.startswith('down'):q=np.where(q<0,float(adj[4:])/100*q,q)
    if adj=='continuous':q=q*(.5+abs(p-.5))
    if adj=='ridge25':q=.75*q+.25*ridge
    if adj.startswith('joint'):
        w=float(adj[5:])/100;q=q*(1-w)+w*joint
    if adj.startswith(('temp','cut')):
        t=float(adj[4:])/10 if adj.startswith('temp') else 1.
        cut=float(adj[3:])/100 if adj.startswith('cut') else .5
        pp=expit((logit(np.clip(p,1e-6,1-1e-6))-logit(cut))/t)
        q=q+2*(pp-p);p=pp
    return q,p
def score(v,q,p):
    out=metrics(v,q.mean(0),p.mean(0))
    out['sd']=abs(v-q).mean(1).std()
    out['J']=out['objective']+.25*(out['wrong']+out['sd'])
    return out
def folder_for(name):
    path=root/name
    path.mkdir(exist_ok=True)
    return path
def save(path,arrays,info):
    assert all(np.isfinite(a).all() for a in arrays.values())
    file=path/'predictions.npz'
    np.savez_compressed(path/'pending.npz',**arrays)
    os.replace(path/'pending.npz',file)
    hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [file,*path.glob('*.pt')]}
    tmp=path/'pending.json';tmp.write_text(json.dumps(dict(info,hashes=hashes,status='Completed'),default=lambda a:a.item()))
    os.replace(tmp,path/'run.json')
def verify(path):
    run=json.loads((path/'run.json').read_text())
    assert run['status']=='Completed'
    for name,h in run['hashes'].items():assert hashlib.sha256((path/name).read_bytes()).hexdigest()==h
    return run
def run(ch,i):
    t=time.monotonic();s=f'{ch:02d}';src=P/('res'+s);d=folder_for('inner'+s+'_'+str(i))
    if (d/'run.json').exists():
        assert verify(d)['sig']==signature
        return
    x,spec=features(ch)
    old=np.load(src/f'G{s}_{i}.npz')
    with zipfile.ZipFile(src/f'G{s}_{i}.zip') as z:
        cfg=json.loads(z.read('run.json'))['profiles']['locked']
    assert not cfg['confidence']
    ls=np.load(src/f'L{s}_{i}.npz');vs=np.load(src/f'V{s}_{i}.npz')
    join=lambda ar,key:np.concatenate([ar[f'{j}_{key}'] for j in range(4)])
    v=join(ls,'v');idx=join(ls,'idx');g=groups[idx]
    assert np.array_equal(idx,join(old,'idx')) and np.array_equal(idx,join(vs,'idx'))
    ridge=join(ls,'R1')[:,:13]
    k=int(abs(v[:,None]-ridge).mean(0).argmin())
    ridge=np.tile(ridge[:,k],(10,1))
    joint=join(vs,'tuned_joint')[:,0].T
    fs=[]
    for j in range(4):
        w=cache('inner01',i,j)
        a,b=w['a'],w['idx'];anchor=np.zeros(len(y))
        anchor[a]=y[a]-w['r'];anchor[b]=y[b]-w['v']
        assert np.array_equal(b,idx[j*42:j*42+42]) and np.allclose(w['v'],v[j*42:j*42+42])
        fs.append(split(x,spec,a,b,w['r'],anchor,i,j))
    out=dict(idx=idx,v=v)
    results=[]
    def record(head,mode,adj,q,p):
        key=f'{head}_{mode}_{adj}'
        out[key]=np.stack([q,p],-1)
        row=dict(ch=ch,dev=i,head=head,loss=mode,adjust=adj,key=key,**score(v,q,p))
        results.append(row);return row
    for name,q in [('ridge',ridge),('joint',joint)]:record(name,'base','base',q,expit(q))
    for head in ['locked','oneMagnitude']:
        c=dict(cfg,single=int(head=='oneMagnitude'))
        vals={'base':np.concatenate([old[f'{j}_{head}'] for j in range(4)],axis=1)}
        for mode in losses[1:]:
            vals[mode]=vals['base'] if mode=='balanced' and c['balance'] else np.concatenate([train(f,c,mode,d) for f in fs],axis=1)
        def test(mode,adj):
            q,p=vals[mode].transpose(2,0,1)
            return record(head,mode,adj,*apply(q,p,adj,ridge,joint))
        base=test('base','base')
        def best(rows):
            return min([base]+[r for r in rows if r['mae']<=base['mae']+.01],key=lambda r:r['J'])
        a=best([test(mode,'base') for mode in losses[1:]])
        b=best([test('base',adj) for adj in adjust[1:]])
        if a!=base and b!=base:test(a['loss'],b['adjust'])
    save(d,out,dict(sig=signature,results=results,config=cfg,seconds=time.monotonic()-t,alpha_index=k))
    print(ch,i,round(time.monotonic()-t,2),flush=True)
if __name__=='__main__':
    for ch in [20,7]:
        for i in range(1,6):run(ch,i)
