"""Re-score all Phase 6 arms from verified private predictions, including paired uncertainty."""
from p6_objective import *
def audit(stages):
    scores=[];pairs=[];hashes=[]
    for stage in stages:
        ch=7 if stage=='P6Seven' else 20
        details=pd.read_csv(stage+'_details.csv')
        for i in range(1,6):
            d,a=ref(ch,i);idx=d['idx'];r=d['v'];ix=boot(groups[idx])
            assert len(set(idx))==168 and set(idx).isdisjoint(folds[i-1][2])
            parts=[];base=[];files=0;seconds=0
            for j in range(4):
                folder=private/f'{stage}_{i}_{j}'
                m,v=read(folder);parts.append(v);seconds+=m['seconds'];files+=len(m['hashes'])
                assert m['status']=='Completed' and np.array_equal(v['idx'],idx[j*42:j*42+42])
                _,b=read(private/'P5_verified'/f'P5F{ch}_{i}_{j}')
                base.append(b['MAE10'])
                if stage=='P6Align':
                    for count,size in [(4,5),(4,10),(6,10)]:
                        seen=[]
                        for h in range(count):
                            meta,nested=read(folder/f'fold{count}_mlp{size}_{h}')
                            files+=len(meta['hashes']);seen.extend(nested['idx'])
                        assert sorted(seen)==sorted(cache('inner01',i,j)['a'])
            hashes.append(dict(stage=stage,dev=i,files=files,seconds=seconds))
            baseline=np.concatenate(base,axis=1).mean(0)
            for row in details[details.dev==i].itertuples():
                key=row.key
                q=a['Expert'].mean(0) if key=='Expert' else np.concatenate([v[key] for v in parts],axis=1).mean(0)
                for k,val in metrics(r,q,groups[idx],y[idx]).items():assert abs(val-getattr(row,k))<1e-6
                if key=='P5':assert np.allclose(q,baseline)
                gain=abs(r-baseline)-abs(r-q)
                pairs.append(dict(stage=stage,key=key,dev=i,**effect(r,q,baseline,ix),win=gain.mean()>1e-7,
                    better=(gain>1e-7).mean(),worse=(gain< -1e-7).mean(),median=np.median(gain)))
        s=pd.read_csv(stage+'_summary.csv')
        np.testing.assert_allclose(s.mae,details.groupby('key').mae.mean()[s.key],atol=1e-6)
        scores.append(s.drop(columns=['gain','win']).assign(stage=stage,ch=ch))
    paired=pd.DataFrame(pairs);summary=pd.concat(scores).merge(paired.groupby(['stage','key'])[['gain','better','worse','win']].mean().reset_index(),on=['stage','key'])
    refrow=summary.query("stage=='P6O' and key=='P5'").iloc[0]
    summary['eligible']=(summary.ch==20)&(summary.gain>=.01)&(summary.win>=.8)
    for k in ['pd','iowa','wrong','direction','balanced']:
        sign=1 if k in ['direction','balanced'] else -1
        summary.eligible &= sign*(summary[k]-refrow[k])>=-.01
    for k,df in [('all',summary),('paired',paired),('verification',pd.DataFrame(hashes))]:
        df.to_csv('phase6_'+k+'.csv',index=False,float_format='%.8g')
    print(len(summary),sum(a['files'] for a in hashes),sum(summary.eligible))
    print(paired.query("stage=='P6O' and key=='mae_0'").round(4).to_string(index=False))
def anchors_audit():
    rows=[]
    for i in range(1,6):
        for j in range(4):
            m,d=read(private/f'P6anc_{i}_{j}')
            for key in ['h']+[v for v in d.files if v.startswith('loss')]:
                h=d[key]
                rows.append(dict(dev=i,fold=j,fit=key,cache_delta=m['delta'],start=h[0].mean(),end=h[-1].mean(),
                    last10_drop=(h[-11]-h[-1]).mean(),best_epoch=h.argmin(0).mean()+1,endpoint_best=(h.argmin(0)==79).mean()))
    df=pd.DataFrame(rows);df.to_csv('phase6_anchor.csv',index=False,float_format='%.8g')
    print(df.groupby(df.fit.str[:5]).mean(numeric_only=True).round(4).to_string())
if __name__=='__main__':
    anchors_audit()
    audit(['P6O','P6R','P6Seed','P6S','P6M','P6Seven']+(['P6Align'] if len(sys.argv)==2 else []))
