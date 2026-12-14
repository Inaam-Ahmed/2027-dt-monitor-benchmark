"""Make LaTeX table bodies from bench outputs. usage: python gen_tables.py"""
import json, glob, numpy as np
import os
L=lambda f: json.load(open(f)) if os.path.exists(f) else None
B=L('bench21.json'); BW=L('benchW.json'); B22=L('bench22.json'); B22W=L('bench22W.json')
cfg=json.load(open('final_cfg.json')); H=cfg['H']; LR=cfg['LR']; W=cfg['W']
NAMES=[('twin','GRU twin'),('arx','ARX twin'),('ar','Outputs-only'),('fc','Forecaster'),('dual','Twin + command'),('pca','PCA'),('ae','Autoencoder'),('iforest','Isolation Forest')]
NAMES=[x for x in NAMES if x[0] in B['main']]
def f3(x): return f'{x:.3f}'
def best(col,names,B,hi=True):
    v={n:B['main'][n]['mean'][col] for n,_ in names if n in B['main']}; return max(v,key=v.get) if hi else min(v,key=v.get)
def bold(s,cond): return '\\textbf{'+s+'}' if cond else s
out={}
# main table
rows=[]; cols=['P','R','F1','FPR','eTaP','eTaR','eF1','AUC']
bst={c:best(c,NAMES,B, c!='FPR') for c in cols}
for n,lab in NAMES:
    m=B['main'][n]['mean']; s=B['main'][n]['std']; ns=len(B['main'][n]['per_seed'])
    ci=B['boot'][n]['ci']
    e=f3(m['eF1'])+(f'$\\pm${s["eF1"]:.3f}' if ns>1 else '')
    r=[lab, bold(f3(m['P']),bst['P']==n), bold(f3(m['R']),bst['R']==n), bold(f3(m['F1']),bst['F1']==n), f'{100*m["FPR"]:.2f}',
       bold(f3(m['eTaP']),bst['eTaP']==n), bold(f3(m['eTaR']),bst['eTaR']==n), bold(e,bst['eF1']==n), f'[{ci[0]:.3f}, {ci[1]:.3f}]',
       bold(f3(m['AUC']),bst['AUC']==n), f'{m["det"]:.1f}', f'{m["dmed"]:.0f}/{m["dp90"]:.0f}']
    rows.append(' & '.join(r)+' \\\\')
out['main']='\n'.join(rows)
# stats + cost
def tm(n):
    if n in ('twin','ar','fc'):
        ms=[json.load(open(f)) for f in glob.glob(f'final/meta_{n}_s*_W{W}_h{H}_lr{LR:g}.json')]
        return np.mean([m['train_s'] for m in ms]), np.mean([m['lat_ms'] for m in ms])
    if n=='arx':
        m=min([json.load(open(f)) for f in glob.glob('arxout/meta_arx_s0_W*.json')],key=lambda m:m['val_mse'])
        return m['train_s'],m['lat_ms']
    if n=='dual':
        a=tm('twin'); b=tm('fc'); return a[0]+b[0], a[1]+b[1]
    ms=[json.load(open(f))[n] for f in glob.glob('baseout/meta_base_s*.json')]
    return np.mean([m['train_s'] for m in ms]), np.mean([m['lat_ms'] for m in ms])
rows=[]
for n,lab in NAMES:
    b=B['boot'][n]; mt=B['matched'][n]; mf=np.mean([x['0.003']['eF1'] for x in mt]); md=np.mean([x['0.003']['det'] for x in mt])
    t,l=tm(n)
    if n=='twin': d='---'; p='---'
    else:
        dd=b['diff_vs_twin']; d=f'{dd[0]:+.3f} [{dd[1]:+.3f}, {dd[2]:+.3f}]'; pv=b['p_two_sided']; p='$<$0.001' if pv<0.001 else f'{pv:.3f}'
    rows.append(f'{lab} & {d} & {p} & {mf:.3f} & {md:.1f} & {t:.0f} & {l:.2f} \\\\')
out['stats']='\n'.join(rows)
json.dump(out,open('tables.json','w'),indent=1)
for k,v in out.items(): print('%%',k); print(v)
# ---- window table: GRU vs ARX at equal windows (21.03) ----
rows=[]
for w in (5,10,30,60):
    t=BW['main'].get(f'twin_W{w}'); a=BW['main'].get(f'arx_W{w}')
    tg=f"{t['mean']['eF1']:.3f}" + (f"$\\pm${t['std']['eF1']:.3f}" if t and len(t['per_seed'])>1 else '') if t else '---'
    td=f"{t['mean']['det']:.1f}" if t else '---'
    ag=f"{a['mean']['eF1']:.3f}" if a else '---'; ad=f"{a['mean']['det']:.0f}" if a else '---'
    rows.append(f'{w} & {tg} & {td} & {ag} & {ad} \\\\')
out['window']='\n'.join(rows)
# ---- sensitivity grid (eTaPR F1 mean over seeds) ----
rows=[]
GK=[f'K{K}_q{Q}' for K in (1,10,30) for Q in (0.995,0.999,0.9999)]
for n,lab in NAMES:
    if n not in B['grid']: continue
    g=B['grid'][n]; vals=[np.mean([x[k] for x in g]) for k in GK]
    rows.append(lab+' & '+' & '.join(f'{v:.3f}' for v in vals)+' \\\\')
out['grid']='\n'.join(rows)
# ---- attack types + localization (21.03) ----
from attack_types import CAT
NT={k:sum(1 for x in CAT if x==k) for k in ('PV','SP','CO','SP+CO')}
out['ntypes']=NT
rows=[]
for n,lab in NAMES:
    ty=B['types'][n]; tt=[np.mean([x[k] for x in ty]) for k in ('PV','SP','CO','SP+CO')]
    lo=B['loc'].get(n)
    if lo:
        al=np.mean([x['alarmed_ok']/max(1,x['alarmed_n']) for x in lo])*100; mj=np.mean([x['majority_on_alarmed']/max(1,x['alarmed_n']) for x in lo])*100
        aa=np.mean([x['all_ok']/x['all_n'] for x in lo])*100; ma=np.mean([x['majority_all']/x['all_n'] for x in lo])*100
        ls=f'{al:.0f} / {mj:.0f} & {aa:.0f} / {ma:.0f}'
    else: ls='--- & ---'
    rows.append(lab+' & '+' & '.join(f'{v:.1f}' for v in tt)+' & '+ls+' \\\\')
out['types']='\n'.join(rows)
# ---- HAI 22.04 ----
rows=[]
if B22 is None: B22={'main':{}}
N22=[('twin','GRU twin'),('arx','ARX twin'),('fc','Forecaster'),('dual','Twin + command'),('pca','PCA'),('ae','Autoencoder'),('iforest','Isolation Forest')]
b22={c:best(c,N22,B22,c!='FPR') for c in ['F1','eF1','AUC']} if B22['main'] else {}
for n,lab in N22:
    if n not in B22['main']: continue
    m=B22['main'][n]['mean']; s=B22['main'][n]['std']; ns=len(B22['main'][n]['per_seed']); ci=B22['boot'][n]['ci']
    e=f3(m['eF1'])+(f'$\\pm${s["eF1"]:.3f}' if ns>1 else '')
    if n=='twin': d='---'
    else:
        dd=B22['boot'][n]['diff_vs_twin']; d=f'{dd[0]:+.3f}'
    rows.append(f"{lab} & {bold(f3(m['F1']),b22['F1']==n)} & {100*m['FPR']:.2f} & {bold(e,b22['eF1']==n)} & [{ci[0]:.3f}, {ci[1]:.3f}] & {d} & {bold(f3(m['AUC']),b22['AUC']==n)} & {m['det']:.1f} \\\\")
out['h22']='\n'.join(rows)
json.dump(out,open('tables.json','w'),indent=1)
for k,v in out.items(): print('%%',k); print(v)
# ---- merged main table (21.03) ----
rows=[]
bst={c:best(c,NAMES,B, c!='FPR') for c in ['P','R','F1','eF1','AUC','det']}
mat={n:np.mean([x['0.003']['eF1'] for x in B['matched'][n]]) for n,_ in NAMES}; bm=max(mat,key=mat.get)
for n,lab in NAMES:
    m=B['main'][n]['mean']; s=B['main'][n]['std']; ns=len(B['main'][n]['per_seed']); b=B['boot'][n]; ci=b['ci']
    e=f3(m['eF1'])+(f'$\\pm${s["eF1"]:.3f}' if ns>1 else '')
    if n=='twin': d='---'; p='---'
    else:
        dd=b['diff_vs_twin']; d=f'{dd[0]:+.3f} [{dd[1]:+.3f}, {dd[2]:+.3f}]'; pv=b['p_two_sided']; p='$<$0.001' if pv<0.001 else f'{pv:.3f}'
    t,l=tm(n)
    r=[lab+f' ({ns})', bold(f3(m['P']),bst['P']==n), bold(f3(m['R']),bst['R']==n), bold(f3(m['F1']),bst['F1']==n), f'{100*m["FPR"]:.2f}',
       bold(e,bst['eF1']==n), f'[{ci[0]:.3f}, {ci[1]:.3f}]', d, p, bold(f'{mat[n]:.3f}',bm==n), bold(f3(m['AUC']),bst['AUC']==n),
       bold(f'{m["det"]:.1f}',bst['det']==n), f'{m["dmed"]:.0f}/{m["dp90"]:.0f}', f'{t:.1f}' if t<10 else f'{t:.0f}', f'{l:.2f}']
    rows.append(' & '.join(r)+' \\\\')
out['big']='\n'.join(rows)
json.dump(out,open('tables.json','w'),indent=1)
print('%% big'); print(out['big'])
