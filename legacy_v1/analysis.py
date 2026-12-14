"""Per-monitor detection delay and per-attack-type detection (alarm overlap), 3-seed means."""
import numpy as np, json, common as c, evalall as E
from attack_types import CAT
UI=np.array(c.UI)
Y=np.concatenate([y[:,0] for y in c.YT]); R=c.ranges(Y); CAT=np.array(CAT)
def alarms(zv,zt):
    m,p=E.metr(zv.mean(1),[z.mean(1) for z in zt]); return m,p
def per_seed(name,s):
    if name in('twin','ar','fc','arx'):
        if name=='arx': zv,zt=E.zres('res_arx_s0_W10.npz')
        else: zv,zt=E.zres(f'res_{name}_s{s}_W60.npz')
        return alarms(zv,zt)
    if name=='dual':
        zv_t,zt_t=E.zres(f'res_twin_s{s}_W60.npz'); zv_f,zt_f=E.zres(f'res_fc_s{s}_W60.npz')
        return alarms(np.concatenate([zv_t,zv_f[:,UI]],1),[np.concatenate([a,b[:,UI]],1) for a,b in zip(zt_t,zt_f)])
    b=np.load(f'base_s{s}.npz'); return E.metr(b[name+'_val'],[b[f'{name}_t{i}'] for i in range(5)])
out={}
for name in ('twin','arx','ar','dual','fc','pca','ae','iforest'):
    L=[]
    for s in ((0,) if name=='arx' else (0,1,2)):
        m,p=per_seed(name,s)
        hit=np.array([p[a:b+1].any() for a,b in R]); d=np.array([np.argmax(p[a:b+1]) for a,b in R if p[a:b+1].any()])
        m.update(hit=int(hit.sum()),delay_med=float(np.median(d)) if len(d) else np.nan,delay_p90=float(np.percentile(d,90)) if len(d) else np.nan,
                 **{f'hit_{k}':int(hit[CAT==k].sum()) for k in ('PV','SP','CO','SP+CO')})
        L.append(m)
    out[name]={k:[float(np.mean([x[k] for x in L])),float(np.std([x[k] for x in L]))] for k in L[0]}
    print(f'{name:8s}',' '.join(f'{k}={v[0]:.3f}' for k,v in out[name].items()))
json.dump(out,open('analysis.json','w'),indent=1)
