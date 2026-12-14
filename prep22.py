import pandas as pd, numpy as np, glob, re, sys
D=sys.argv[1] if len(sys.argv)>1 else 'hai-22.04'; out=sys.argv[2] if len(sys.argv)>2 else 'hai22.npz'
trs=[pd.read_csv(f) for f in sorted(glob.glob(D+'/train*.csv'))]
tes=[pd.read_csv(f) for f in sorted(glob.glob(D+'/test*.csv'))]
tr=pd.concat(trs)
feat=[c for c in tr.columns if c not in ('Attack','timestamp') and tr[c].std()>0]
mn=tr[feat].min(); mx=tr[feat].max()
norm=lambda d:np.clip(((d[feat]-mn)/(mx-mn)).values.astype(np.float32),-10,10)
# HAI 22.04 has a single attack label; replicate it in the 4-column layout (per-process labels unavailable)
lab=lambda d: np.stack([d['Attack'].values]+[np.zeros(len(d))]*3,1).astype(np.int8)
np.savez_compressed(out, feat=np.array(feat), **{f'train{i}':norm(d) for i,d in enumerate(trs)},
  **{f'test{i}':norm(d) for i,d in enumerate(tes)}, **{f'ytest{i}':lab(d) for i,d in enumerate(tes)})
print(len(feat), [len(d) for d in trs], [len(d) for d in tes], [int(d['Attack'].sum()) for d in tes])
print(feat)
