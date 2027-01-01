"""A finite panel; choose per development set without accessing original test predictions."""
from distribution import *
def panel():
    return [
        profile(4,1,8,lr=.015,drop=0.,wd=.005,epochs=60,ratio=1.4),
        profile(8,2,16,lr=.008,style='res',heads='partial',activation='tanh',drop=.05,ratio=1.3,sign=.6),
        profile(16,2,32,lr=.005,style='gate',heads='separate',cos=True,batch=42,epochs=32,mode='alternate',risk=.08),
        profile(24,1,16,lr=.005,init=.9,norm=True,activation='silu',wd=.01,scale=.85,risk=.15),
        profile(32,3,64,lr=.004,style='res',activation='relu',cos=True,wd=.03,drop=.2,mode='staged'),
        profile(64,2,125,lr=.002,style='gate',opt='Adam',wd=.001,epochs=30,sign=.2),
        profile(128,4,32,lr=.002,style='res',norm=True,epochs=24,drop=.2,cos=True,mag=.3),
        profile(16,1,8,lr=.002,projection='learned',init=.7,drop=.15,sign=.2,risk=.1),
        profile(24,2,16,lr=.025,style='res',opt='SGD',wd=.003,cos=True,epochs=48,ratio=.75)]
def study_block(f,path,settings):
    out={};cfg={}
    for j,c in enumerate(settings['profiles']):
        vals,cc=fit(f,path,settings['keys'],c,settings['seeds'])
        for key in settings['keys']:
            k=key+'@'+str(j);out[k]=vals[key];cfg[k]=cc[key]
            out['aux_'+k]=vals['aux_'+key+'_p']
    return out,cfg
if __name__=='__main__':
    execute('E',study_block,dict(keys=sys.argv[2:],profiles=panel(),seeds=[7,17,27,37,47]),dependencies=[__file__,'distribution.py'])
