import numpy as np, common as c, json
from evalall import zres, metr, localize
from attack_types import CAT
PV=np.array([int(x=='PV') for x in CAT])
UI=np.array(c.UI)
Y=np.concatenate([y[:,0] for y in c.YT]); R=c.ranges(Y)
rows={}
for seed in (0,1,2):
    zv_t,zt_t=zres(f'res_twin_s{seed}_W60.npz'); zv_f,zt_f=zres(f'res_fc_s{seed}_W60.npz'); zv_a,zt_a=zres(f'res_ar_s{seed}_W60.npz')
    cfg={'twin':(zv_t,zt_t),'ar':(zv_a,zt_a),'fc':(zv_f,zt_f),'cmd':(zv_f[:,UI],[z[:,UI] for z in zt_f]),
         'dual':(np.concatenate([zv_t,zv_f[:,UI]],1),[np.concatenate([a,b[:,UI]],1) for a,b in zip(zt_t,zt_f)])}
    for k,(v,T) in cfg.items():
        m,p=metr(v.mean(1),[z.mean(1) for z in T])
        hit=np.array([p[s:e+1].any() for s,e in R])
        m['pv_hit']=int(hit[PV==1].sum()); m['spco_hit']=int(hit[PV==0].sum())
        if k in('twin','ar','dual','fc'):
            Zl=T if k!='dual' else zt_t
            if k=='fc': Zl=[z[:,np.array(c.YI)] for z in T]
            ok,n=localize(Zl,p,c.YT); m['loc_ok']=ok; m['loc_n']=n
        rows.setdefault(k,[]).append(m)
d=np.load
for seed in (0,1,2):
    b=np.load(f'base_s{seed}.npz')
    for k in ('iforest','pca','ae'):
        m,p=metr(b[k+'_val'],[b[f'{k}_t{i}'] for i in range(5)])
        hit=np.array([p[s:e+1].any() for s,e in R]); m['pv_hit']=int(hit[PV==1].sum()); m['spco_hit']=int(hit[PV==0].sum())
        rows.setdefault(k,[]).append(m)
S={}
for k,L in rows.items():
    S[k]={a:(float(np.mean([x[a] for x in L])),float(np.std([x[a] for x in L]))) for a in L[0]}
    print(f'{k:8s}',' '.join(f'{a}={m:.3f}±{s:.3f}' for a,(m,s) in S[k].items()))
json.dump(S,open('summary_W60.json','w'),indent=1)
