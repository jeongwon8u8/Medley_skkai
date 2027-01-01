"""20ch v3. Run from next with the private root as argument 1."""
from common import *
from sklearn.linear_model import LogisticRegression,Ridge
from sklearn.svm import SVC
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import RandomForestClassifier,ExtraTreesClassifier,GradientBoostingClassifier
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.neural_network import MLPClassifier
from sklearn.kernel_ridge import KernelRidge

def prior(f):
    d,a=ref(20,f.i)
    sl=slice(f.j*42,f.j*42+42)
    assert np.array_equal(d['idx'][sl],f.b)
    return a['Expert'][:,sl]

def project(x,t,k):
    return PLSRegression(n_components=k,scale=False).fit(x[:len(t)],t).transform(x)

def screen(f,path,settings):
    n=f.n;t=(f.r>0).astype(int);out={};cfg={}
    def put(k,q):
        out[k]=np.atleast_2d(q)
        cfg[k]=dict(seed_count=len(out[k]),input='20ch',recipe=k)
    pc=f.pc[:,:16]
    for k,maker in dict(logit=lambda s:LogisticRegression(C=.05),linear=lambda s:SVC(kernel='linear',C=.03),
        rbf=lambda s:SVC(C=1.5),rf=lambda s:RandomForestClassifier(n_estimators=80,min_samples_leaf=5,random_state=s),
        extra=lambda s:ExtraTreesClassifier(n_estimators=80,min_samples_leaf=5,random_state=s),
        boost=lambda s:GradientBoostingClassifier(n_estimators=35,max_depth=2,random_state=s),
        mlp=lambda s:MLPClassifier((12,),alpha=.1,max_iter=120,learning_rate_init=.01,random_state=s)).items():
        put('diag_'+k,[2*maker(s).fit(pc[:n],t).predict(pc[n:])-1 for s in ([7,17,27] if k in ['rf','extra','boost','mlp'] else [7])])
    put('diag_majority',np.full(len(f.b),1 if t.mean()>=.5 else -1))
    put('diag_pls',np.sign(PLSRegression(n_components=2,scale=False).fit(f.x[:n],t).predict(f.x[n:]).ravel()-.5))
    for k in [1,4,12]:
        for key,target in [('pls',f.r),('da',t)]:
            z=project(f.x,target,k)
            put('P18_'+key+str(k),Ridge(40).fit(z[:n],f.r).predict(z[n:]))
        z=project(f.x,t,k)
        put('P18_log'+str(k),2*LogisticRegression(C=.05).fit(z[:n],t).predict_proba(z[n:])[:,1]-1)
    put('P18_lda',2*LinearDiscriminantAnalysis(solver='lsqr',shrinkage='auto').fit(f.pc[:n,:64],t).predict_proba(f.pc[n:,:64])[:,1]-1)
    for k in [32,128]:
        cols=np.argsort(abs(f.x[:n].T@(2*t-1)))[-k:]
        a=f.x[:,cols]
        put('P18_sparsePLS'+str(k),Ridge(40).fit(project(a,t,2)[:n],f.r).predict(project(a,t,2)[n:]))
        z=a@np.linalg.svd(a[:n],full_matrices=False)[2][:8].T
        put('P18_spca'+str(k),Ridge(40).fit(z[:n],f.r).predict(z[n:]))
    c=f.c
    for k,reg in [('raw',None),('linear',Ridge(0.001)),('ridge',Ridge(20)),('rbf',KernelRidge(alpha=2,kernel='rbf'))]:
        a=f.x if reg is None else f.x-reg.fit(c[:n],f.x[:n]).predict(c)
        q=Ridge(10000).fit(a[:n],f.r).predict(a[n:])
        put('P14_'+k,q)
        if k=='raw':base=q
        else:put('P14_parallel_'+k,(base+q)/2)
    return out,cfg

def diagnostic():
    rows=[]
    for i in range(1,6):
        d,a=ref(20,i);r=d['v'];q=a['Expert'].mean(0)
        _,p=read(root/f'G_{i}')
        votes=[np.concatenate([p[f'{j}_{k[2:]}'] for j in range(4)],1).mean(0) for k in p.files if k.startswith('0_diag_') and 'majority' not in k]
        hit=(np.array(votes+[v.mean(0) for v in a.values()])*r>0).mean(0)
        for key,m in [('all',hit>=0),('hard',hit<=.2),('mixed',(hit>.2)&(hit<.8)),('easy',hit>=.8)]:
            if not m.any():continue
            err=lambda v:abs(r-v)[m].mean()
            rows.append(dict(dev=i,group=key,n=sum(m),down=(r[m]<0).mean(),pd=(groups[d['idx'][m]]=='pd_eeg').mean(),
                clinical=err(0),expert=err(q),perfect_sign=err(np.sign(r)*abs(q)),perfect_size=err(np.sign(q)*abs(r)),
                nonnegative_size_opt=err(np.where(q*r>0,r,0)),perfect_gate=np.minimum(abs(r-q),abs(r))[m].mean()))
    pd.DataFrame(rows).to_csv('oracle.csv',index=False,float_format='%.7g')
if __name__=='__main__':
    execute('G',screen,{},dependencies=['direction_screen.py'])
    diagnostic()
