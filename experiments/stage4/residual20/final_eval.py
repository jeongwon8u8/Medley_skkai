"""Evaluation executable reads only locked settings. No re-ranking."""
from focus import *
import joint_eval as net
import torch as T
from sklearn.model_selection import KFold
from scipy.stats import spearmanr
T.set_num_threads(1)
decision=json.loads(Path('focus_decision.json').read_text())
assert decision['signature']==signature
assert decision['config_hash']==hashlib.sha256(Path('focus_lock.csv').read_bytes()).hexdigest()
lock=pd.read_csv('focus_lock.csv')
runid=hashlib.sha256(b''.join(Path(k).read_bytes() for k in [__file__,'joint_eval.py','focus_lock.csv'])).hexdigest()
raw={r['subject_uid']:r for r in rows(archive.read('reproduction/kit/clinical_raw_210.csv'))}
C=np.array([[float(raw[k][s] or 'nan') for s in ['age','sex','motor','motor_missing']] for k in ids])
def clinical(a,ids,transfer=False):
    c=C.copy()
    for t in ['all'] if transfer else ['pd_eeg','iowa']:
        ix=np.ones(len(c),bool) if t=='all' else groups==t
        v=c[a[ix[a]],2]
        c[ix,2]=np.nan_to_num((c[ix,2]-np.nanmean(v))/np.nanstd(v))
    return std(c[ids],len(a))
def transfer_anchor(a,b):
    path=folder_for('clinical_'+groups[a[0]]+runid[:8])
    if (path/'run.json').exists():
        verify(path);return np.load(path/'predictions.npz')['base']
    base=np.full(len(y),np.nan)
    pairs=[(a[j],a[k]) for j,k in KFold(4,shuffle=True,random_state=42).split(a)]+[(a,b)]
    for j,(tr,te) in enumerate(pairs):
        x=T.tensor(clinical(tr,np.r_[tr,te],True),dtype=T.float32)
        n=len(tr);target=T.tensor(y[tr]-y[tr].mean(),dtype=T.float32)
        T.manual_seed(7)
        params=[]
        for m,k in [(4,16),(16,8),(8,1)]:
            for shape in [(10,m,k),(10,1,k)]:
                params.append(T.nn.Parameter(T.empty(shape).uniform_(-m**-.5,m**-.5)))
        def mlp(z):
            w,d,u,e,v,h=params
            return (T.nn.functional.gelu(T.nn.functional.gelu(z@w+d)@u+e)@v+h).squeeze(-1)
        opt=T.optim.AdamW(params,lr=.01,weight_decay=.01)
        ck=path/f'{j}.pt';hist=[]
        if ck.exists():
            state=T.load(ck,weights_only=True)
            for dest,src in zip(params,state['p']):dest.data.copy_(src)
            opt.load_state_dict(state['opt']);hist=state['hist']
        for ep in range(len(hist),80):
            opt.zero_grad()
            loss=((mlp(x[:n])-target)**2).mean(1)
            loss.sum().backward();opt.step();hist.append(loss.detach())
            T.save(dict(p=[p.detach() for p in params],opt=opt.state_dict(),hist=hist),ck.with_suffix('.tmp'))
            os.replace(ck.with_suffix('.tmp'),ck)
        base[te]=mlp(x[n:]).detach().numpy().mean(0)+y[tr].mean()
    save(path,dict(base=base),dict(source=groups[a[0]]))
    return base
def comparisons(x,a,b,h,base,transfer):
    n=len(a);ixx=np.r_[a,b,h];xx=std(x[ixx],n);c=clinical(a,ixx,transfer)
    def fit(xx,residual):
        t=y[a]-base[a] if residual else y[a]
        q=grid(xx[:n],t,xx[n:],np.array([1e4]) if transfer else np.logspace(-1,5,13))
        if residual:q=q+base[ixx[n:],None]
        k=0 if transfer else int(abs(q[:len(b)]-y[b,None]).mean(0).argmin())
        return q[len(b):,k]-base[h]
    return dict(clinical=np.zeros(len(h)),eeg=fit(xx,False),
        direct=fit(np.c_[xx,c],False),ridge=fit(xx,True))
def run(ch,i,a,b,h,base,tag,transfer=False):
    start=time.monotonic()
    path=folder_for(tag+'_'+str(ch)+'_'+str(i)+'_'+runid[:8])
    if (path/'run.json').exists():
        verify(path);return dict(np.load(path/'predictions.npz'))
    x,s=features(ch)
    r=y[a]-base[a];f=split(x,s,a,h,r,base,i,0)
    row=lock.query("ch==@ch and dev==@i").iloc[0]
    config=json.loads(row.config);joint=json.loads(row.joint)
    head,mode,adjust=row.expert.split('_')
    assert not joint['skip'] and not joint['mini']
    comp=comparisons(x,a,b,h,base,transfer)
    f.v=np.zeros(len(h));f.m=np.zeros(len(a));f.mv=np.zeros(len(h))
    f.scale=max(.1,1.4826*np.median(abs(r-np.median(r))))
    if ch==20 and not transfer:
        cached=np.load(private/f'F20_{i}.npz')
        assert np.array_equal(cached['idx'],h)
        qj=cached['joint'].T
    else:
        ep=joint.pop('epoch')
        net.private=path
        qj=net.fit(f,[joint],list(range(7,100,10)),tag+str(ch))[0][:,0,:,ep//10-1].T
    vals=train(f,config,mode,path)
    q,p=apply(*vals.transpose(2,0,1),adjust,comp['ridge'],qj)
    arrays=dict(idx=h,base=base[h],joint=qj.mean(0),expert=q.mean(0),p=p.mean(0),
        seeds=q,joint_seeds=qj,theta_alpha=np.exp(s[h,:,8]).mean(1),alpha=np.exp(s[h,:,6]).mean(1),**comp)
    save(path,arrays,dict(tag=tag,ch=ch,i=i,lock=decision['config_hash'],seconds=time.monotonic()-start))
    verify(path)
    print(tag,ch,i,flush=True)
    return arrays
models=['clinical','eeg','direct','ridge','joint','expert']
def records(ch,source=None):
    if source is None:
        cases=[run(ch,i,a,b,h,data['B'][i-1,ix],'outer') for i,(a,b,h) in enumerate(folds,1)]
        return {k:np.concatenate([w[k] for w in cases],axis=-1) for k in cases[0]}
    a=np.flatnonzero(groups==source);h=np.flatnonzero(groups!=source)
    base=transfer_anchor(a,h)
    cases=[run(ch,i,a,np.array([],int),h,base,source,True) for i in range(1,6)]
    return {k:cases[0][k] if k in ['idx','base'] else np.mean([w[k] for w in cases],axis=0) for k in cases[0]}
def summarize(ch,d,group,scope):
    idx=d['idx'];ii=groups[idx]==group if group!='all' else np.ones(len(idx),bool)
    actual=y[idx][ii];base=d['base'][ii];v=actual-base;g=groups[idx][ii]
    rng=np.random.default_rng(514)
    sample=np.column_stack([rng.choice(np.where(g==t)[0],(10000,sum(g==t))) for t in np.unique(g)])
    for model in models:
        q=d[model][ii];pred=base+q;err=abs(v-q)
        gain=abs(v-d['ridge'][ii])-err
        lo,hi=np.quantile(gain[sample].mean(1),[.025,.975])
        direction=(q*v>0).astype(float)-(d['ridge'][ii]*v>0)
        dl,du=np.quantile(direction[sample].mean(1),[.025,.975])
        stats=metrics(v,q,d['p'][ii] if model=='expert' else expit(q))
        if model=='clinical':stats.update(brier=np.nan,ece=np.nan)
        diag={}
        for key in ['theta_alpha','alpha']:
            if np.std(q)>1e-10:
                diag[key+'_q']=spearmanr(d[key][ii],q).statistic
                diag[key+'_gain']=spearmanr(d[key][ii],abs(v)-err).statistic
        yield dict(scope=scope,ch=ch,cohort=group,n=len(v),model=model,**stats,
            r2=1-np.mean(err**2)/actual.var(),pearson=np.corrcoef(actual,pred)[0,1],
            spearman=spearmanr(actual,pred).statistic,improved_n=sum(abs(v)>err+1e-8),
            gain_ridge=gain.mean(),lo=lo,hi=hi,dz=gain.mean()/gain.std(ddof=1) if gain.std() else 0,
            dir_gain=direction.mean(),dir_lo=dl,dir_hi=du,**diag)
if __name__=='__main__':
    results=[];seedlog=[]
    for ch in [7,20]:
        d=records(ch)
        assert len(set(d['idx']))==210
        assert abs(abs(y[d['idx']]-d['base']-d['ridge']).mean()-{7:2.391882,20:2.376606}[ch])<1e-5
        for group in ['all','pd_eeg','iowa']:results.extend(summarize(ch,d,group,'outer'))
        for k in ['seeds','joint_seeds']:
            for j,q in enumerate(d[k]):
                for i,sel in enumerate(np.split(np.arange(210),5),1):
                    v=y[d['idx'][sel]]-d['base'][sel]
                    seedlog.append(dict(ch=ch,model=k,fold=i,seed=7+10*j,mae=abs(v-q[sel]).mean(),direction=(v*q[sel]>0).mean()))
    pd.DataFrame(seedlog).to_csv('final_seeds.csv',index=False)
    pd.DataFrame(results).to_csv('final_outer.csv',index=False,float_format='%.8g')
    transfer=[]
    for source in ['pd_eeg','iowa']:
        for ch in [7,20]:
            d=records(ch,source)
            transfer.extend(summarize(ch,d,groups[d['idx'][0]],'source_'+source))
    pd.DataFrame(transfer).to_csv('final_transfer.csv',index=False,float_format='%.8g')
