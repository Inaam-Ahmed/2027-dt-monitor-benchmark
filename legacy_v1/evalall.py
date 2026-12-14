import numpy as np, glob, json, common as c, sys
from sklearn.metrics import roc_auc_score
Y=np.concatenate([yt[:,0] for yt in c.YT])
K=10; Q=0.999
if __name__=="__main__" and len(sys.argv)>2: K=int(sys.argv[1]); Q=float(sys.argv[2])
def metr(val,S):
    thr=np.quantile(c.smooth(val,K),Q); s=np.concatenate([c.smooth(x,K) for x in S]); p=(s>thr).astype(int)
    e=c.etapr(Y,p); pt=c.point(Y,p)
    return dict(P=pt['P'],R=pt['R'],F1=pt['F1'],FPR=pt['FPR'],eTaP=e['eTaP'],eTaR=e['eTaR'],eF1=e['f1'],det=e['det'],AUC=roc_auc_score(Y,s)),p
def zres(f):
    d=np.load(f); val=d['val']; mu=val.mean(0); sd=val.std(0)+1e-6
    return ((val-mu)/sd)**2, [((d[f't{i}']-mu)/sd)**2 for i in range(5)]
def localize(Z,p,yfull):
    # Z: list of per-var z^2 (outputs only); p: alarms; yfull: labels with P1..P3
    Zc=np.concatenate(Z); L=np.concatenate(yfull); proc=c.PROC
    ok=n=0
    for s,e in c.ranges(L[:,0]):
        a=p[s:e+1]
        if a.sum()==0: continue
        rows=Zc[s:e+1][a==1]
        g=[rows[:,proc==k].mean() for k in (1,2,3,4)]
        true=[k for k in (1,2,3) if L[s:e+1,k].any()]
        n+=1; ok+=int((int(np.argmax(g))+1) in true)
    return ok,n
def main():
    R={}
    for f in sorted(glob.glob('res_*.npz')):
        name=f[4:-4]; zv,zt=zres(f)
        m,p=metr(zv.mean(1),[z.mean(1) for z in zt])
        if name.startswith('twin') or name.startswith('ar'):
            ok,n=localize(zt,p,c.YT); m['loc']=f'{ok}/{n}'
        R[name]=m
    for f in sorted(glob.glob('base_s*.npz')):
        d=np.load(f); s=f[5:-4]
        for k in ('iforest','pca','ae'):
            R[f'{k}_{s}'],_=metr(d[k+'_val'],[d[f'{k}_t{i}'] for i in range(5)])
    for k,v in R.items(): print(f'{k:16s}',' '.join(f'{a}={b:.4f}' if isinstance(b,float) else f'{a}={b}' for a,b in v.items()))
    json.dump({k:{a:(float(b) if not isinstance(b,str) else b) for a,b in v.items()} for k,v in R.items()},open(f'results_K{K}_Q{Q}.json','w'),indent=1)
if __name__=='__main__': main()
