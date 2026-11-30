"""Run with the clinical ZIP, source TSVs, checkpoint and output directory."""
import argparse
import copy
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.model_selection import KFold
from sklearn.linear_model import Ridge
from run import C0, C1, MOTOR, UID, load_package, add_raw

def scale(train, frames):
    mu = train.mean()
    sd = train.std(ddof=0).replace(0,1.)
    if 'sex' in mu:
        mu['sex'],sd['sex'] = 0.,1.
    return [torch.from_numpy(((f-mu)/sd).to_numpy(dtype=np.float32)) for f in frames]

def fit_ridge(x,y,v,vy):
    candidates=[Ridge(alpha=a).fit(x,y) for a in (0.1,1,10,100)]
    return min(candidates,key=lambda m:np.abs(m.predict(v)-vy).mean())

def train_net(net, x, y, val, vy, base, valbase, test, testbase):
    optim=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.01)
    def preds(inp):
        return net(inp).reshape(len(inp),-1)
    best=np.inf
    state=copy.deepcopy(net.state_dict())
    # Epoch zero permits exactly zero correction when validation prefers it.
    if isinstance(net,nn.Sequential):
        best=np.abs(valbase-vy).mean()
    wait=0
    y=torch.tensor(y,dtype=torch.float32)
    for _ in range(200):
        net.train()
        for batch in torch.randperm(len(x)).split(16):
            p=preds(x[batch])+torch.as_tensor(base[batch],dtype=torch.float32)[:,None]
            target=y[batch,None].expand_as(p)
            loss=nn.functional.huber_loss(p,target)
            optim.zero_grad()
            loss.backward()
            optim.step()
        net.eval()
        with torch.no_grad():
            score=np.abs(preds(val).mean(1).numpy()+valbase-vy).mean()
        if score<best:
            best=score
            state=copy.deepcopy(net.state_dict())
            wait=0
        else:
            wait+=1
            if wait>=20: break
    net.load_state_dict(state)
    net.eval()
    with torch.no_grad(): return preds(test).mean(1).numpy()+testbase

def residual(tr,va,te,seed):
    frames=[tr,va,te]
    core=scale(tr[MOTOR],[g[MOTOR] for g in frames])
    extras=scale(tr[C1[3:]],[g[C1[3:]] for g in frames])
    y,vy=[g.moca_total.to_numpy(dtype=np.float32) for g in (tr,va)]
    ridge=fit_ridge(core[0],y,core[1],vy)
    valbase,testbase=[ridge.predict(z) for z in core[1:]]
    oof=np.empty(len(y),np.float32)
    for fit,hold in KFold(5,shuffle=True,random_state=42).split(tr):
        a,b=scale(tr.iloc[fit][MOTOR],[tr.iloc[fit][MOTOR],tr.iloc[hold][MOTOR]])
        # Outer validation selects alpha. No held-out inner-training labels enter this fit.
        oof[hold]=Ridge(alpha=ridge.alpha).fit(a,y[fit]).predict(b)
    linear=fit_ridge(extras[0],y-oof,extras[1],vy-valbase)
    torch.manual_seed(seed)
    net=nn.Sequential(nn.Linear(2,4),nn.GELU(),nn.Linear(4,1))
    nn.init.zeros_(net[-1].weight)
    nn.init.zeros_(net[-1].bias)
    neural=train_net(net,extras[0],y,extras[1],vy,oof,valbase,extras[2],testbase)
    return {'motor_ridge_check':testbase,'linear_correction':testbase+linear.predict(extras[2]),'residual_encoder':neural}

def main(args):
    data,splits=load_package(args.package)
    add_raw(data,args.pd,'pd_eeg')
    add_raw(data,args.iowa,'iowa')
    pdids=data.query("cohort=='pd_eeg'").dropna(subset=C1).index
    iowaids=data.query("cohort=='iowa'").dropna(subset=MOTOR).index
    scenarios=[('C0_all',data.index,C0),('iowa_motor_matched_C0',iowaids,C0),
        ('iowa_motor',iowaids,MOTOR),('pd_eeg_motor_matched_C0',pdids,C0),
        ('pd_eeg_motor',pdids,MOTOR),('pd_C1',pdids,C1)]
    for exp,ids,features in scenarios:
        if args.model=='residual' and exp!='pd_C1':continue
        for fold,rows in splits[splits[UID].isin(ids)].groupby('fold_id'):
            tr,va,te=[data.loc[rows.loc[rows.split==s,UID]] for s in ('train','val','test')]
            y,vy=[g.moca_total.to_numpy(dtype=np.float32) for g in (tr,va)]
            if args.model=='residual':
                predictions=residual(tr,va,te,args.seed)
            elif args.model=='tabm':
                from tabm import TabM
                x,v,t=scale(tr[features],[g[features] for g in (tr,va,te)])
                torch.manual_seed(args.seed)
                net=TabM.make(n_num_features=len(features),d_out=1,k=4,d_block=16,n_blocks=1,dropout=0.0)
                means=[np.full(len(g),y.mean(),dtype=np.float32) for g in (tr,va,te)]
                predictions={'TabM':train_net(net,x,y,v,vy,means[0],means[1],t,means[2])}
            else:
                from tabicl import TabICLRegressor
                model=TabICLRegressor(model_path=str(args.ckpt),device='cpu',n_estimators=8,random_state=args.seed,n_jobs=1)
                model.fit(tr[features].to_numpy(),y)
                predictions={'TabICLv2':model.predict(te[features].to_numpy())}
            result=[pd.DataFrame(dict(experiment=exp,fold=fold,seed=args.seed,model=k,subject_uid=te.index,
                    moca=te.moca_total.to_numpy(),prediction=p)) for k,p in predictions.items()]
            pd.concat(result).to_csv(args.out/f'{args.model}-{args.seed}-{exp}-{fold}.csv',index=False)
            print(exp,fold,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for key in ['package','pd','iowa','ckpt','out']:
        p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--model',choices=['tabm','tabicl','residual'],required=True)
    p.add_argument('--seed',type=int,required=True)
    args=p.parse_args()
    torch.set_num_threads(1)
    args.out.mkdir(exist_ok=True,parents=True)
    main(args)
