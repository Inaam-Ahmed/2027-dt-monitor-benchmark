"""Full evaluation: per-seed metrics, block-bootstrap CIs and paired tests, matched-FPR comparison,
localization vs. majority baseline, per-type counts, delays, threshold/smoothing grid.
usage: HAI_NPZ=... python bench.py registry.json out.json [--types] [--loc]"""
import numpy as np, json, sys, common as c
from sklearn.metrics import roc_auc_score
REG=json.load(open(sys.argv[1])); OUTF=sys.argv[2]; TYPES='--types' in sys.argv; LOC='--loc' in sys.argv
Y=np.concatenate([y[:,0] for y in c.YT]); R=c.ranges(Y); NA=len(R)
LAB=np.concatenate(c.YT); UI=np.array(c.UI); YI=np.array(c.YI)
def zres(f):
    d=np.load(f); val=d['val']; mu=val.mean(0); sd=val.std(0)+1e-6
    return ((val-mu)/sd)**2, [((d[f't{i}']-mu)/sd)**2 for i in range(c.NTE)]
CACHE={}
def load(spec):
    """returns (val_score, test_score_list, per-output z2 list or None)"""
    key=json.dumps(spec)
    if key in CACHE: return CACHE[key]
    k=spec['kind']
    if k=='res':
        zv,zt=zres(spec['file']); out=(zv.mean(1),[z.mean(1) for z in zt],zt)
    elif k=='fc':  # forecaster predicts all channels; keep outputs for localization
        zv,zt=zres(spec['file']); out=(zv.mean(1),[z.mean(1) for z in zt],[z[:,YI] for z in zt])
    elif k=='dual':
        zv_t,zt_t=zres(spec['twin']); zv_f,zt_f=zres(spec['fc'])
        v=np.concatenate([zv_t,zv_f[:,UI]],1); t=[np.concatenate([a,b[:,UI]],1) for a,b in zip(zt_t,zt_f)]
        out=(v.mean(1),[z.mean(1) for z in t],zt_t)
    else:
        b=np.load(spec['file']); n=spec['name']; out=(b[n+'_val'],[b[f'{n}_t{i}'] for i in range(c.NTE)],None)
    CACHE[key]=out; return out
def alarms(v,T,K,Q,thr=None):
    s=np.concatenate([c.smooth(x,K) for x in T])
    if thr is None: thr=np.quantile(c.smooth(v,K),Q)
    return (s>thr).astype(np.int8), s
def metrics(p,s):
    e=c.etapr(Y,p); pt=c.point(Y,p)
    hit=np.array([p[a:b+1].any() for a,b in R]); d=np.array([np.argmax(p[a:b+1]) for a,b in R if p[a:b+1].any()])
    return dict(P=pt['P'],R=pt['R'],F1=pt['F1'],FPR=pt['FPR'],eTaP=e['eTaP'],eTaR=e['eTaR'],eF1=e['f1'],det=e['det'],
                AUC=roc_auc_score(Y,s),alarmed=int(hit.sum()),dmed=float(np.median(d)) if len(d) else np.nan,dp90=float(np.percentile(d,90)) if len(d) else np.nan),hit
def tci(x):
    x=np.asarray(x,float); n=len(x)
    if n<2: return [float(x.mean()),float('nan'),float('nan')]
    from scipy.stats import t
    h=t.ppf(0.975,n-1)*x.std(ddof=1)/np.sqrt(n); return [float(x.mean()),float(x.mean()-h),float(x.mean()+h)]
K0=10;Q0=0.999
res={'main':{},'types':{},'loc':{},'matched':{},'grid':{},'boot':{}}
ALARM={}
for name,specs in REG.items():
    rows=[];alist=[]
    for spec in specs:
        v,T,Z=load(spec); p,s=alarms(v,T,K0,Q0); m,hit=metrics(p,s); alist.append(p)
        sv=c.smooth(v,K0); m['shift']=float(np.median(s[Y==0])/np.median(sv)); m['tail']=float(np.quantile(sv,Q0)/np.median(sv))
        if 'file' in spec and spec['kind'] in ('res','fc'):
            d=np.load(spec['file']); m['val_mse']=float((d['val']**2).mean())
            tn=np.concatenate([d[f't{i}'] for i in range(c.NTE)]); m['test_normal_mse']=float((tn[(Y==0)&(np.abs(tn).sum(1)>0)]**2).mean())
        rows.append(m)
        if TYPES:
            from attack_types import CAT
            C=np.array(CAT); res['types'].setdefault(name,[]).append({k:int(hit[C==k].sum()) for k in ('PV','SP','CO','SP+CO')})
        if LOC and Z is not None:
            Zc=np.concatenate(Z); proc=c.PROC; ok=n=okall=0; maj=0; nall=0; majall=0
            for (a,b) in R:
                true=[k for k in (1,2,3) if LAB[a:b+1,k].any()]
                gall=[Zc[a:b+1][:,proc==k].mean() for k in (1,2,3,4)]
                nall+=1; okall+=int(int(np.argmax(gall))+1 in true); majall+=int(1 in true)
                pa=p[a:b+1]
                if pa.sum()==0: continue
                rr=Zc[a:b+1][pa==1]; g=[rr[:,proc==k].mean() for k in (1,2,3,4)]
                n+=1; ok+=int(int(np.argmax(g))+1 in true); maj+=int(1 in true)
            res['loc'].setdefault(name,[]).append(dict(alarmed_ok=ok,alarmed_n=n,majority_on_alarmed=maj,all_ok=okall,all_n=nall,majority_all=majall))
        # matched point FPR (oracle threshold on test normal samples) for comparison only
        mm={}
        for tgt in (0.001,0.003,0.005):
            s_norm=s[Y==0]; thr=np.quantile(s_norm,1-tgt); pm=(s>thr).astype(np.int8); mt,_=metrics(pm,s); mm[str(tgt)]=dict(eF1=mt['eF1'],det=mt['det'],FPR=mt['FPR'])
        res['matched'].setdefault(name,[]).append(mm)
        # threshold/smoothing grid
        g={}
        for K in (1,10,30):
            for Q in (0.995,0.999,0.9999):
                pg,sg=alarms(v,T,K,Q); e=c.etapr(Y,pg); g[f'K{K}_q{Q}']=e['f1']
        res['grid'].setdefault(name,[]).append(g)
    ALARM[name]=alist
    res['main'][name]={'per_seed':rows,'mean':{k:float(np.nanmean([r.get(k,np.nan) for r in rows])) for k in rows[0]},
                       'std':{k:float(np.nanstd([r.get(k,np.nan) for r in rows])) for k in rows[0]},'eF1_tci':tci([r['eF1'] for r in rows])}
    print(name,' '.join(f'{k}={v:.3f}' for k,v in res['main'][name]['mean'].items()),flush=True)
# block bootstrap over attack events (blocks split mid-way between consecutive attacks)
mids=[0]+[(R[i][1]+R[i+1][0])//2 for i in range(NA-1)]+[len(Y)]
blocks=[(mids[i],mids[i+1]) for i in range(NA)]
rng=np.random.default_rng(0); B=int(__import__("os").environ.get("NBOOT","1000")); draws=[rng.integers(0,NA,NA) for _ in range(B)]
def f1_draw(p,idx):
    yy=np.concatenate([Y[a:b] for a,b in (blocks[i] for i in idx)]); pp=np.concatenate([p[a:b] for a,b in (blocks[i] for i in idx)])
    return c.etapr(yy,pp)['f1']
BS={}
for name,al in ALARM.items():
    BS[name]=np.array([np.mean([f1_draw(p,idx) for p in al]) for idx in draws])
    res['boot'][name]={'ci':[float(np.percentile(BS[name],2.5)),float(np.percentile(BS[name],97.5))]}
REF=[k for k in REG if k.startswith('twin')][0]
for name in ALARM:
    if name==REF: continue
    d=BS[name]-BS[REF]
    res['boot'][name]['diff_vs_'+REF]=[float(d.mean()),float(np.percentile(d,2.5)),float(np.percentile(d,97.5))]
    res['boot'][name]['p_two_sided']=float(min(1,2*min((d<=0).mean(),(d>=0).mean())))
    # exact McNemar on per-attack eTaPR detection (seed-majority)
print({k:v for k,v in res['boot'].items()})
json.dump(res,open(OUTF,'w'),indent=1,default=float)
