"""Last local comparison of kernel offset and amplitude. No patient filtering."""
from p5_refine import *
def balance(f,path):
    d,r,z,a=design(f);k=a['group'];out={};cfg={}
    for up,dn,offset in [(1.15,.8,-.06),(1.15,.8,-.09),(1.15,.8,-.12),(1.15,.8,-.15),
                          (1,.8,.03),(1,.8,.06),(.95,.85,.03),(1.05,.8,.03)]:
        q,_=calibrated_gate(z,r,d['raw'],k,up,dn,200,offset)
        for amp in [.85,.9,.95,1.]:
            if amp==1 and offset in [-.06,.06]:continue
            key=f'{up}_{dn}_{offset}_{amp}'
            out[key]=amp*q;cfg[key]=[up,dn,200,offset,amp]
    return out,cfg
if __name__=='__main__':run('P5B',balance,['p5_balance.py','p5_refine.py'])
