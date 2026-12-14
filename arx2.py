"""Linear ARX twin y_t = A [u_{t-L+1..t}; y_{t-L..t-1}] + b, ridge regression on normal data.
usage: arx2.py L outdir [lam|auto]   lam=auto picks lambda by one-step MSE on held-out normal validation data."""
import numpy as np, sys, json, time, os, common as c
L=int(sys.argv[1]); OUT=sys.argv[2]; LAM=sys.argv[3] if len(sys.argv)>3 else 'auto'
os.makedirs(OUT,exist_ok=True)
UI,YI=np.array(c.UI),np.array(c.YI)
def feats(X,rows):
    F=[X[rows-k][:,UI] for k in range(L)]+[X[rows-1-k][:,YI] for k in range(L)]
    return np.concatenate(F+[np.ones((len(rows),1),np.float32)],1).astype(np.float64), X[rows][:,YI].astype(np.float64)
t0=time.time(); G=None; B=None; N=0; V=[]
for X in c.TRAIN:
    n=len(X); cut=int(n*0.9); rows=np.arange(L,cut,2)
    for b in range(0,len(rows),20000):
        F,Y=feats(X,rows[b:b+20000]); G=F.T@F if G is None else G+F.T@F; B=F.T@Y if B is None else B+F.T@Y; N+=len(F)
    V.append(np.arange(cut+60,n))
def fit(lam): return np.linalg.solve(G+lam*N*np.eye(len(G)),B)
def resid(X,rows,A):
    out=[]
    for b in range(0,len(rows),20000):
        F,Y=feats(X,rows[b:b+20000]); out.append((Y-F@A).astype(np.float32))
    return np.concatenate(out)
grid=[1e-9,1e-8,1e-7,1e-6,1e-5,1e-4,1e-3] if LAM=='auto' else [float(LAM)]
best=None; scores={}
for lam in grid:
    A=fit(lam); v=np.concatenate([resid(X,r[::5],A) for X,r in zip(c.TRAIN,V)]); mse=float((v**2).mean()); scores[lam]=mse
    if best is None or mse<best[1]: best=(lam,mse,A)
lam,mse,A=best; ttrain=time.time()-t0
val=np.concatenate([resid(X,r,A) for X,r in zip(c.TRAIN,V)])
out={}
for i,X in enumerate(c.TEST):
    rows=np.arange(L,len(X)); r=np.zeros((len(X),len(YI)),np.float32); r[rows]=resid(X,rows,A); out[f't{i}']=r
# latency: one step = build one feature vector + matrix-vector product
X=c.TEST[0]; t1=time.perf_counter()
for t in range(L,L+500): F,_=feats(X,np.array([t])); F@A
lat=(time.perf_counter()-t1)/500
tag=f'arx_s0_W{L}'
np.savez_compressed(f'{OUT}/res_{tag}.npz',val=val,**out)
json.dump(dict(tag=tag,lam=lam,val_mse=mse,grid={str(k):v for k,v in scores.items()},train_s=ttrain,lat_ms=lat*1e3,nparam=int(A.size)),open(f'{OUT}/meta_{tag}.json','w'))
print('ok',tag,'lam',lam,'val',mse,scores,'train_s',round(ttrain,1),'lat_ms',round(lat*1e3,3))
