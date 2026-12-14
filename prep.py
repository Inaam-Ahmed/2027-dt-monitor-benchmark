import pandas as pd, numpy as np, glob, sys
D=sys.argv[1]; out=sys.argv[2]
trs=[pd.read_csv(f) for f in sorted(glob.glob(D+'/train*.csv.gz'))]
tes=[pd.read_csv(f) for f in sorted(glob.glob(D+'/test*.csv.gz'))]
tr=pd.concat(trs)
feat=[c for c in tr.columns if not c.startswith('attack') and c!='time' and tr[c].std()>0]
mn=tr[feat].min(); mx=tr[feat].max()
norm=lambda d:((d[feat]-mn)/(mx-mn)).values.astype(np.float32)
np.savez_compressed(out, feat=np.array(feat),
  **{f'train{i}':norm(d) for i,d in enumerate(trs)},
  **{f'test{i}':norm(d) for i,d in enumerate(tes)},
  **{f'ytest{i}':d[['attack','attack_P1','attack_P2','attack_P3']].values.astype(np.int8) for i,d in enumerate(tes)})
print(len(feat))
