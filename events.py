import numpy as np, common as c, sys
from evalall import zres
from attack_types import CAT
PV=np.array([int(x=='PV') for x in CAT]); assert len(PV)==50
K=10;Q=0.999
def chan(seed):
    zv_t,zt_t=zres(f'res_twin_s{seed}_W60.npz'); zv_f,zt_f=zres(f'res_fc_s{seed}_W60.npz'); UI=np.array(c.UI)
    out={}
    for name,v,T in [('twin',zv_t,zt_t),('cmd',zv_f[:,UI],[z[:,UI] for z in zt_f]),('fc',zv_f,zt_f)]:
        thr=np.quantile(c.smooth(v.mean(1),K),Q); s=np.concatenate([c.smooth(z.mean(1),K) for z in T])
        out[name]=s/thr
    return out
Y=np.concatenate([y[:,0] for y in c.YT]); R=c.ranges(Y)
for seed in sys.argv[1:]:
    o=chan(seed)
    hit={k:np.array([v[s:e+1].max()>1 for s,e in R]) for k,v in o.items()}
    for g,mask in (('PV-spoof',PV==1),('SP/CO only',PV==0)):
        print(seed,g,int(mask.sum()),'twin',int(hit['twin'][mask].sum()),'cmd',int(hit['cmd'][mask].sum()),'either',int((hit['twin']|hit['cmd'])[mask].sum()),'fc',int(hit['fc'][mask].sum()))
