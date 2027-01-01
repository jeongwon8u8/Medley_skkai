from p5_stack import *
from torch import nn
def design(f):
    d=stack(f);n=f.n
    r=y[f.a]-d['base'][:n,0]
    z=std(d['z'],n).clip(-5,5)
    a={k:d[k].mean(1) for k in d.files if k not in ['z','base']}
    return d,r,z,a

def gate(z,r,u,v,seed,width=8,depth=1,lr=.004,drop=.1,wd=.03,penalty=.1,init='prior',prior=.3):
    T.manual_seed(seed);n=len(r);layers=[];dim=z.shape[1]
    for i in range(depth):
        layers.extend([nn.Linear(dim,width),nn.GELU(),nn.Dropout(drop)]);dim=width
    net=nn.Sequential(*layers,nn.Linear(dim,1))
    if init=='prior':
        nn.init.zeros_(net[-1].weight);nn.init.constant_(net[-1].bias,np.log(prior/(1-prior)))
    opt=T.optim.AdamW(net.parameters(),lr=lr,weight_decay=wd)
    X=T.Tensor(z);t=T.Tensor(r);log=[]
    for _ in range(40):
        g=net(X[:n]).flatten().sigmoid()
        q=(1-g)*T.Tensor(u[:n])+g*T.Tensor(v[:n])
        loss=abs(q-t).mean()+penalty*(F.relu(t.sign()*q-2*abs(t))+F.relu(-t.sign()*q)).mean()+.2*((g-prior)**2).mean()
        opt.zero_grad();loss.backward();opt.step();log.append(loss.item())
    net.eval()
    with T.no_grad():return net(X[n:]).flatten().sigmoid().numpy(),log
def adaptive(f,path):
    n=f.n;d,r,z,a=design(f);out={};logs={}
    u=a['up'];v=a['kernel'];p=.7*u+.3*v
    def risk(mat,alpha=300):
        return Ridge(alpha).fit(z[:n],abs(mat[:n]-r[:,None])).predict(z[n:])
    def blend(x,y,w):return x[n:]+w*(y[n:]-x[n:])
    def prob(label):return LogisticRegression(C=.01).fit(z[:n],label).predict_proba(z[n:])[:,1]
    for x,yv,name in [(u,v,'base'),(u,a['group'],'group'),(u,a['multi'],'multi'),(u,a['huber'],'huber'),(a['light'],a['heavy'],'condition')]:
        winner=abs(x[:n]-r)>abs(yv[:n]-r)
        weight=prob(winner)
        if name=='condition':out['patientKernel']=.7*u[n:]+.3*blend(x,yv,weight);continue
        out[name+'Logistic']=blend(x,yv,weight)
        out[name+'Linear']=blend(x,yv,Ridge(200).fit(z[:n],winner.astype(float)).predict(z[n:]).clip(0,1))
        for kind,params in [('MLP',dict(drop=0.,wd=0.,penalty=0.,init='random')),('reg',{})]:
            rows=[]
            for seed in [7,17,27]:
                w,h=gate(z,r,x,yv,seed,**params)
                rows.append(blend(x,yv,w));logs[name+kind+str(seed)]=h
            out[name+kind]=np.stack(rows)
    agreement=u*v>0
    confidence=abs(d['z'][:,9]-.5)*2
    err=prob(p[:n]*r<0)
    for key,base in [('fixed',p),('robust',.7*u+.3*a['huber'])]:
        out[key+'confidence']=base[n:]*(.6+.4*confidence[n:])
        out[key+'agreement']=base[n:]*np.where(agreement[n:],1,.5)
        out[key+'shrink']=base[n:]*(1-.5*err)
        out[key+'reject']=base[n:]*(err<.48)
        out[key+'cap']=base[n:].clip(-1.5,1.5)
        options=base[:,None]*np.array([0,.5,1,1.5])
        out[key+'scaling']=(softmax(-risk(options)/.15,axis=1)*options[n:]).sum(1)
    for up in [1,1.15,1.3,1.45,1.6]:
        for down in [.75,1,1.25]:
            if up in [1,1.15,1.3,1.45] and down==1:continue
            out[f'scale{up}_{down}']=.7*scale(d['raw'][n:].T,up,down)+.3*v[n:]
    choices=np.column_stack([a['raw'],v,a['down'],a['huber'],np.zeros(len(v)),p])
    for alpha in [50,500]:
        loss=risk(choices,alpha);w=softmax(-loss/.2,axis=1)
        out[f'choice{alpha}']=choices[n:][np.arange(len(loss)),loss.argmin(1)]
        out[f'mixture{alpha}']=(w*choices[n:]).sum(1)
        out[f'prior{alpha}']=.8*p[n:]+.2*out[f'mixture{alpha}']
    np.savez(path/'history.npz',**logs)
    return out,dict(inputs=z.shape[1],epochs=40)
if __name__=='__main__':run('P5A',adaptive,['p5_gate.py','p5_stack.py','p5_kernel.py'])
