"""Small residual and uncertainty controls for D3. No neural or outer retraining."""
from direction import *
from dscore import report
thresholds=[.25,.5,.75,1.,1.5]
cutoffs=[0,.45,.55,.65]
for i in range(1,6):
    path=private/f'T20_{i}.zip'
    sig=hashlib.sha256(Path(__file__).read_bytes()+Path('study.py').read_bytes()).hexdigest()
    if path.exists():
        with zipfile.ZipFile(path) as z:assert json.loads(z.read('run.json'))['sig']==sig
        continue
    start=time.monotonic();out={};weights={};settings={}
    for j in range(4):
        f=Split(i,j)
        n=f.n;anc=std(f.anchor[:,None],n)
        X=np.c_[f.pc0[:,:16],anc,f.pc0[:,:4]*anc]
        out[f'{j}_idx']=f.b
        for th in thresholds:
            labels=np.where(abs(f.r)<th,1,np.where(f.r>0,2,0))
            for reg in [.005,.025,.125]:
                model=LogisticRegression(C=reg,max_iter=1000).fit(X[:n],labels)
                assert list(model.classes_)==[0,1,2]
                p=model.predict_proba(X[n:])
                weights[f'{j}_{th}_{reg}']=np.c_[model.coef_,model.intercept_]
                for cutoff in cutoffs:
                    name=f'D3linear@{th}_{reg}_{cutoff}'
                    settings[name]=[th,reg,cutoff]
                    q=(p[:,2]-p[:,0])*((p.argmax(1)!=1)&(p.max(1)>=cutoff))
                    out[f'{j}_{name}']=np.c_[q,p[:,2]+.5*p[:,1]][None]
    src=path.with_suffix('.npz')
    np.savez_compressed(src,**out)
    coef=private/f'T20_weights_{i}.npz'
    np.savez_compressed(coef,**weights)
    with zipfile.ZipFile(path.with_suffix('.tmp'),'w',zipfile.ZIP_DEFLATED) as z:
        for p in [src,coef]:z.write(p,p.name)
        z.writestr('run.json',json.dumps(dict(sig=sig,profiles=settings,seeds=[],seconds=time.monotonic()-start,
            status='Completed',sha={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [src,coef]})))
    os.replace(path.with_suffix('.tmp'),path)
report('T20',False)
