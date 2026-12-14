"""GRU models with label-free validation tracking.
usage: twin2.py mode seed W hidden lr maxep outdir
mode: twin (u_t + past y -> y_t), ar (past y -> y_t), fc (past x -> x_t)
Early stopping on one-step MSE of held-out NORMAL validation data (no attack labels)."""
import numpy as np, torch, torch.nn as nn, sys, time, json, os, copy
import common as c
torch.set_num_threads(4)
mode=sys.argv[1]; seed=int(sys.argv[2]); W=int(sys.argv[3]); H=int(sys.argv[4]); LR=float(sys.argv[5]); EP=int(sys.argv[6]); OUT=sys.argv[7]
PAT=3
os.makedirs(OUT,exist_ok=True); tag=f'{mode}_s{seed}_W{W}_h{H}_lr{LR:g}'
torch.manual_seed(seed); np.random.seed(seed)
UI,YI=np.array(c.UI),np.array(c.YI)
def build(X):
    if mode=='twin': inp=np.concatenate([X[1:,UI],X[:-1][:,YI]],1); tgt=X[1:,YI]
    elif mode=='ar': inp=X[:-1][:,YI]; tgt=X[1:,YI]
    else: inp=X[:-1]; tgt=X[1:]
    return np.ascontiguousarray(inp,np.float32),np.ascontiguousarray(tgt,np.float32)
class M(nn.Module):
    def __init__(s,i,o,h):
        super().__init__(); s.g=nn.GRU(i,h,2,batch_first=True); s.l=nn.Linear(h,o)
    def forward(s,x): z,_=s.g(x); return s.l(z[:,-1])
tr=[build(X) for X in c.TRAIN]
def idx(lo,hi,stride): return np.arange(max(lo,W-1),hi,stride)
trainsets=[];valsets=[]
for inp,tgt in tr:
    n=len(inp); cut=int(n*0.9)
    trainsets.append((inp,tgt,idx(0,cut,5))); valsets.append((inp,tgt,idx(cut+60,n,1)))
off=np.arange(-W+1,1)
def windows(inp,ix): return torch.from_numpy(inp[ix[:,None]+off])
m=M(tr[0][0].shape[1],tr[0][1].shape[1],H); opt=torch.optim.Adam(m.parameters(),LR)
nparam=sum(p.numel() for p in m.parameters())
allix=np.concatenate([np.stack([np.full(len(ix),k),ix],1) for k,(_,_,ix) in enumerate(trainsets)])
def predict(inp,tgt,ix):
    out=[]
    with torch.no_grad():
        for b in range(0,len(ix),4096): out.append(m(windows(inp,ix[b:b+4096])).numpy())
    return tgt[ix]-np.concatenate(out)
def valmse():
    m.eval(); r=np.concatenate([predict(inp,tgt,ix[::5]) for inp,tgt,ix in valsets]); m.train(); return float((r**2).mean())
t0=time.time(); hist=[]; best=(np.inf,None,-1); bad=0
for ep in range(EP):
    perm=np.random.permutation(len(allix)); tot=0
    for b in range(0,len(perm),512):
        sel=allix[perm[b:b+512]]; xs=[];ys=[]
        for k in range(len(trainsets)):
            ii=sel[sel[:,0]==k,1]
            if len(ii): xs.append(windows(trainsets[k][0],ii)); ys.append(torch.from_numpy(trainsets[k][1][ii]))
        x=torch.cat(xs); y=torch.cat(ys)
        loss=((m(x)-y)**2).mean(); opt.zero_grad(); loss.backward(); opt.step(); tot+=loss.item()*len(y)
    v=valmse(); hist.append((tot/len(perm),v)); print(f'ep{ep} train {tot/len(perm):.3e} val {v:.3e} {time.time()-t0:.0f}s',flush=True)
    if v<best[0]: best=(v,copy.deepcopy(m.state_dict()),ep); bad=0
    else:
        bad+=1
        if bad>=PAT: break
ttrain=time.time()-t0
m.load_state_dict(best[1]); m.eval()
val=np.concatenate([predict(*v) for v in valsets])
res={}
for i,X in enumerate(c.TEST):
    inp,tgt=build(X); ix=np.arange(W-1,len(inp)); r=predict(inp,tgt,ix)
    full=np.zeros((len(X),r.shape[1]),np.float32); full[ix+1]=r; res[f't{i}']=full
# single-step latency (batch 1)
inp,tgt=build(c.TEST[0]); ix=np.arange(W-1,W-1+200)
with torch.no_grad():
    for i in ix[:20]: m(windows(inp,np.array([i])))
    t1=time.perf_counter()
    for i in ix: m(windows(inp,np.array([i])))
    lat=(time.perf_counter()-t1)/len(ix)
torch.save(m.state_dict(),f'{OUT}/model_{tag}.pt')
np.savez_compressed(f'{OUT}/res_{tag}.npz', val=val, **res)
json.dump(dict(tag=tag,hist=hist,best_ep=best[2]+1,best_val=best[0],train_s=ttrain,lat_ms=lat*1e3,nparam=nparam),open(f'{OUT}/meta_{tag}.json','w'))
print('done',tag,'best ep',best[2]+1,'val',best[0],'train_s',round(ttrain),'lat_ms',round(lat*1e3,2))
