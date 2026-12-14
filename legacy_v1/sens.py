import numpy as np, common as c, evalall as E, json
out={}
for K in (1,10,30):
  for Q in (0.995,0.999,0.9999):
    E.K=K; E.Q=Q
    for name in ('twin','fc'):
        v=[]
        for s in (0,1,2):
            zv,zt=E.zres(f'res_{name}_s{s}_W60.npz'); m,_=E.metr(zv.mean(1),[z.mean(1) for z in zt]); v.append(m['eF1'])
        out[f'{name} K{K} q{Q}']=float(np.mean(v))
    b=np.load('base_s0.npz'); m,_=E.metr(b['pca_val'],[b[f'pca_t{i}'] for i in range(5)]); out[f'pca K{K} q{Q}']=m['eF1']
for k,v in out.items(): print(k,round(v,3))
json.dump(out,open('sens.json','w'),indent=1)
