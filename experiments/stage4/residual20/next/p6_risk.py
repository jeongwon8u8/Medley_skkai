"""Post-fit coverage-risk audit. Oracle never passed into fitting."""
from p6_objective import *
from scipy.stats import spearmanr
from matplotlib import use
use('Agg')
import matplotlib.pyplot as plt
plt.rcParams['svg.fonttype']='none'
records=[];controls=[];oracle=[]
for i in range(1,6):
    refdata,_=ref(20,i);r=refdata['v'];g=groups[refdata['idx']];ix=boot(g)
    def predictions(stage):
        files=[read(private/f'{stage}_{i}_{j}')[1] for j in range(4)]
        return {k:np.concatenate([v[k] for v in files],axis=1).mean(0) for k in files[0].files if k!='idx'}
    d=predictions('P6S')
    for key,v in d.items():
        mask=abs(v)>1e-8
        def avg(u,m):return u[m].mean() if m.any() else np.nan
        err=abs(r-v)
        records.append(dict(dev=i,key=key,coverage=mask.mean(),mae=err.mean(),risk=avg(err,mask),
            applied_gain=avg(abs(r)-err,mask),abstained_mae=avg(err,~mask),applied_direction=avg(r*v>0,mask),
            wrong=abs(v[r*v<0]).sum()/len(v),over=np.maximum(0,v*np.sign(r)-2*abs(r)).mean()))
    u,k=d['actionExpert'],d['actionKernel']
    w,_=target(r,u,k,1e-10)
    oracle.append(dict(dev=i,convex=abs(r-u-w*(k-u)).mean(),winner=np.minimum(abs(r-u),abs(r-k)).mean(),
                       abstention=np.minimum(abs(r),abs(r-d['actionFusion'])).mean()))
    m=predictions('P6M')
    for key,v in m.items():
        for name in ['clinical_gate','anchor']:
            controls.append(dict(dev=i,key=key,reference=name,**effect(r,v,m[name],ix)))
df=pd.DataFrame(records);df.to_csv('phase6_risk_folds.csv',index=False)
a=df.groupby('key').mean().drop(columns='dev')
a.to_csv('phase6_risk.csv',float_format='%.8g')
pd.DataFrame(controls).to_csv('phase6_modality.csv',index=False,float_format='%.8g')
pd.DataFrame(oracle).to_csv('phase6_oracle.csv',index=False,float_format='%.8g')
fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
for ax,label,title in zip(axes,['mae','risk'],['All patients','Treated by correction']):
    for k,color in zip(['confidence','expected','best'],['#156577','#bd5629','#744d98']):
        t=a[a.index.str.startswith(k+'@')].sort_values('coverage')
        ax.plot(100*t.coverage,t[label],marker='o',ms=4,color=color,label=k)
    ax.axhline(a.loc['actionFusion','mae'],ls='--',lw=1,color='#414852',label='no abstention')
    ax.set(title=title,xlabel='Correction coverage (%)',ylabel='Mean absolute error (points)')
    ax.grid(alpha=.2);ax.legend(fontsize=8)
fig.suptitle('20-channel internal validation · mean of five development sets')
axes[1].set_title('Patients receiving a correction')
fig.savefig('phase6_coverage.svg',metadata={'Date':None})
print(a.loc[['actionFusion','expected@0','confidence@0','best@0']].round(4).to_string())
print(pd.DataFrame(oracle).mean())
