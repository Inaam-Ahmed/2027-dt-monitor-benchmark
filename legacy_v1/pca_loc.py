import numpy as np, common as c, evalall as E
from sklearn.decomposition import PCA
rng=np.random.default_rng(0)
tr=[];va=[]
for X in c.TRAIN:
    n=len(X); cut=int(n*0.9); tr.append(X[:cut]); va.append(X[cut+60:])
tr=np.concatenate(tr); va=np.concatenate(va); sub=tr[rng.choice(len(tr),100000,replace=False)]
p=PCA(0.99,random_state=0).fit(sub); rec=lambda X: X-p.inverse_transform(p.transform(X))
rv=rec(va); mu=rv.mean(0); sd=rv.std(0)+1e-6
zv=((rv-mu)/sd)**2; zt=[((rec(X)-mu)/sd)**2 for X in c.TEST]
m,pr=E.metr(((rv)**2).mean(1),[(rec(X)**2).mean(1) for X in c.TEST])
YI=np.array(c.YI)
ok,n=E.localize([z[:,YI] for z in zt],pr,c.YT); print('pca loc outputs',ok,n)
# all-variables localization using process of every feature
proc_all=np.array([int(f[1]) for f in c.FEAT]); c.PROC=proc_all
ok,n=E.localize(zt,pr,c.YT); print('pca loc all vars',ok,n)
