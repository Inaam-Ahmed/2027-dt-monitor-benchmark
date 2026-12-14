"""Linear ARX twin: y_t = A [u_{t-L+1..t}; y_{t-L..t-1}] + b, fitted by ridge regression on normal data."""
import numpy as np, sys, common as c
L=int(sys.argv[1]) if len(sys.argv)>1 else 10; lam=float(sys.argv[2]) if len(sys.argv)>2 else 1e-3
UI,YI=np.array(c.UI),np.array(c.YI)
def feats(X):
    n=len(X); rows=np.arange(L,n)
    F=[X[rows-k][:,UI] for k in range(L)]+[X[rows-1-k][:,YI] for k in range(L)]
    return np.concatenate(F+[np.ones((len(rows),1),np.float32)],1), X[rows][:,YI], rows
Ftr=[];Ytr=[];V=[]
for X in c.TRAIN:
    n=len(X); cut=int(n*0.9)
    F,Y,_=feats(X[:cut]); Ftr.append(F[::2]); Ytr.append(Y[::2])
    V.append(feats(X[cut+60-L:]))
F=np.concatenate(Ftr).astype(np.float64); Y=np.concatenate(Ytr).astype(np.float64)
A=np.linalg.solve(F.T@F+lam*len(F)*np.eye(F.shape[1]),F.T@Y)
val=np.concatenate([Yv-Fv@A for Fv,Yv,_ in V]).astype(np.float32)
out={}
for i,X in enumerate(c.TEST):
    Fx,Yx,rows=feats(X); r=np.zeros((len(X),len(YI)),np.float32); r[rows]=Yx-Fx@A; out[f't{i}']=r
np.savez_compressed(f'res_arx_s0_W{L}.npz',val=val,**out); print('ok',F.shape)
