import numpy as np, torch, torch.nn as nn, sys, time, json
import common as c
torch.set_num_threads(4)
mode=sys.argv[1]   # 'twin' (inputs u_t + past y), 'ar' (past y only), 'fc' (past all -> all)
seed=int(sys.argv[2]); W=int(sys.argv[3]) if len(sys.argv)>3 else 60; EP=int(sys.argv[4]) if len(sys.argv)>4 else 6
torch.manual_seed(seed); np.random.seed(seed)
UI,YI=np.array(c.UI),np.array(c.YI)
def build(X):
    # input at step k: [u_k, y_{k-1}] (twin) / [y_{k-1}] (ar) / [x_{k-1}] (fc); target y_t (or x_t for fc)
    if mode=='twin': inp=np.concatenate([X[1:,UI],X[:-1][:,YI]],1); tgt=X[1:,YI]
    elif mode=='ar': inp=X[:-1][:,YI]; tgt=X[1:,YI]
    else: inp=X[:-1]; tgt=X[1:]
    return inp.astype(np.float32),tgt.astype(np.float32)
class M(nn.Module):
    def __init__(s,i,o,h=64):
        super().__init__(); s.g=nn.GRU(i,h,2,batch_first=True); s.l=nn.Linear(h,o)
    def forward(s,x): z,_=s.g(x); return s.l(z[:,-1])
tr=[build(X) for X in c.TRAIN]
# hold out the last 10% of each training file as normal validation (temporal)
def idx(n,lo,hi,stride): return np.arange(max(lo,W-1),hi,stride)
trainsets=[];valsets=[]
for inp,tgt in tr:
    n=len(inp); cut=int(n*0.9)
    trainsets.append((inp,tgt,idx(n,0,cut,5))); valsets.append((inp,tgt,idx(n,cut+W,n,1)))
def windows(inp,ix): 
    off=np.arange(-W+1,1); return torch.from_numpy(inp[ix[:,None]+off])
m=M(tr[0][0].shape[1],tr[0][1].shape[1]); opt=torch.optim.Adam(m.parameters(),1e-3)
allix=[(k,i) for k,(_,_,ix) in enumerate(trainsets) for i in ix]
t0=time.time()
for ep in range(EP):
    perm=np.random.permutation(len(allix)); tot=0
    for b in range(0,len(perm),512):
        sel=[allix[j] for j in perm[b:b+512]]
        xs=[];ys=[]
        for k in range(3):
            ii=np.array([i for kk,i in sel if kk==k],int)
            if len(ii): xs.append(windows(trainsets[k][0],ii)); ys.append(torch.from_numpy(trainsets[k][1][ii]))
        x=torch.cat(xs); y=torch.cat(ys)
        loss=((m(x)-y)**2).mean(); opt.zero_grad(); loss.backward(); opt.step(); tot+=loss.item()*len(y)
    print(f'ep{ep} {tot/len(perm):.2e} {time.time()-t0:.0f}s',flush=True)
m.eval()
def predict(inp,tgt,ix):
    out=[]
    with torch.no_grad():
        for b in range(0,len(ix),4096): out.append(m(windows(inp,ix[b:b+4096])).numpy())
    return tgt[ix]-np.concatenate(out)
val=np.concatenate([predict(*v) for v in valsets])
res=[]
for X in c.TEST:
    inp,tgt=build(X); ix=np.arange(W-1,len(inp)); r=predict(inp,tgt,ix)
    # align: residual for row t = index ix+1 in X; pad first W rows with 0
    full=np.zeros((len(X),r.shape[1]),np.float32); full[ix+1]=r; res.append(full)
np.savez_compressed(f'res_{mode}_s{seed}_W{W}.npz', val=val, **{f't{i}':r for i,r in enumerate(res)})
print('done',time.time()-t0)
