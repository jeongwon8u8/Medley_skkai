"""Post hoc diagnosis only. No group label is available to predictors."""
from common import *
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score,balanced_accuracy_score
from scipy.stats import ks_2samp
import zipfile
private=P/'phase4_cc79737';private.mkdir(exist_ok=True)
channels=json.loads(zipfile.ZipFile(P/'LEAD_features_comparison_private.zip').read('FEATURE_MANIFEST.json'))['files']['fast_features/v3/lead_common_20/features_all.npz']['channels']
def difficult():
    hard=np.zeros(len(y));seen=hard.copy();down=hard.copy();parts=[]
    for i in range(1,6):
        d,a=ref(20,i);r=d['v'];idx=d['idx'];_,p=read(root/f'G_{i}')
        votes=[np.concatenate([p[f'{j}_{k[2:]}'] for j in range(4)],1).mean(0) for k in p.files if k.startswith('0_diag_') and 'majority' not in k]
        hit=(np.array(votes+[v.mean(0) for v in a.values()])*r>0).mean(0)
        hard[idx]+=hit<=.2;seen[idx]+=1;down[idx]+=r<0
        parts.append((idx,r,a['Expert'].mean(0)))
    assert (seen==4).all() and sum(hard>=3)==35
    return hard>=3,down,parts
if __name__=='__main__':
    h,down,parts=difficult()
    x,s=features(20);z=x.reshape(210,20,128)
    tab=pd.DataFrame(dict(age=C[:,0],sex=C[:,1],motor=C[:,2],missing=C[:,3],iowa=(groups=='iowa').astype(float),
        norm=np.linalg.norm(x,axis=1),variance=x.var(1)))
    for k,j in [('TAR',8),('alpha',6),('theta',5)]:tab[k]=np.exp(s[:,:,j]).mean(1)
    for j,k in enumerate(channels):tab[k]=np.linalg.norm(z[:,j],axis=1)
    bag=[];buckets=[]
    for i,(idx,r,q) in enumerate(parts,1):
        for j in range(4):
            w=cache('inner01',i,j);b=w['idx'];n=len(w['a'])
            _,_=read(root/f'B_{i}')
            pair=np.load(root/f'B_{i}'/f'base{j}.npz')['pair'][n:]
            anchor=y[b]-w['v']
            bag.append(pd.DataFrame(dict(idx=b,anchor=anchor,eeg=pair[:,1],gap=anchor-pair[:,1],spread=w['spread'])))
        for label,m in [('small',abs(r)<1),('medium',(abs(r)>=1)&(abs(r)<3)),('large',abs(r)>=3)]:
            for value in [True,False]:
                take=m&(h[idx]==value)
                buckets.append(dict(dev=i,hard=value,bucket=label,n=sum(take),error=abs(q-r)[take].sum(),hits=sum(q[take]*r[take]>0)))
    df=pd.DataFrame(buckets).groupby(['hard','bucket']).sum()
    df['mae']=df.error/df.n;df['direction']=df.hits/df.n
    df[['n','mae','direction']].to_csv('P21_size.csv')
    tab=tab.join(pd.concat(bag).groupby('idx').mean())
    stats=[];scores=[]
    for label,mask in [('all',np.ones(210,bool)),('mostly_down',down>=3)]:
        X=tab.values[mask];t=h[mask]
        for model,cols in [('all',np.arange(X.shape[1])),('static',np.arange(30))]:
            pred=np.zeros(len(t));importance=[];phi=[]
            for tr,va in StratifiedKFold(5,shuffle=True,random_state=42).split(X,t):
                xx=X[:,cols];xx=np.where(np.isnan(xx),np.nanmedian(xx[tr],0),xx)
                a=std(xx[np.r_[tr,va]],len(tr));u=a[len(tr):]
                reg=LogisticRegression(C=.03,class_weight='balanced').fit(a[:len(tr)],t[tr])
                pred[va]=reg.predict_proba(u)[:,1]
                phi.extend(abs(u*reg.coef_[0]))
                importance.append(abs(reg.coef_[0]))
            scores.append(dict(group=label,model=model,n=len(t),hard=sum(t),auc=roc_auc_score(t,pred),balanced=balanced_accuracy_score(t,pred>=.5)))
            if model=='all':
                for j,k in enumerate(tab.columns):
                    a,b=[X[t==i,j] for i in [1,0]];a=a[np.isfinite(a)];b=b[np.isfinite(b)]
                    pooled=np.sqrt(((len(a)-1)*a.var(ddof=1)+(len(b)-1)*b.var(ddof=1))/(len(a)+len(b)-2))
                    stats.append(dict(group=label,feature=k,hard_mean=a.mean(),other_mean=b.mean(),hard_median=np.median(a),other_median=np.median(b),
                        d=(a.mean()-b.mean())/max(pooled,1e-10),ks=ks_2samp(a,b).statistic,weight=np.mean(importance,0)[j],linear_shap=np.mean(phi,0)[j]))
    for name,data in [('features',stats),('cv',scores)]:pd.DataFrame(data).to_csv('P21_'+name+'.csv',index=False,float_format='%.7g')
    print(scores)
