import numpy as np, sys, common as c
from sklearn.ensemble import IsolationForest
from sklearn.decomposition import PCA
from sklearn.neural_network import MLPRegressor
seed=int(sys.argv[1]); rng=np.random.default_rng(seed)
tr=[];va=[]
for X in c.TRAIN:
    n=len(X); cut=int(n*0.9); tr.append(X[:cut]); va.append(X[cut+60:])
tr=np.concatenate(tr); va=np.concatenate(va)
sub=tr[rng.choice(len(tr),100000,replace=False)]
out={}
# Isolation Forest: score = -score_samples (higher = more anomalous)
iso=IsolationForest(n_estimators=200,random_state=seed,n_jobs=1).fit(sub)
out['iforest']=lambda X: -iso.score_samples(X)
# PCA reconstruction (components explaining 99% var)
pca=PCA(0.99,random_state=seed).fit(sub)
out['pca']=lambda X: ((X-pca.inverse_transform(pca.transform(X)))**2).mean(1)
ae=MLPRegressor(hidden_layer_sizes=(32,8,32),max_iter=30,random_state=seed).fit(sub,sub)
out['ae']=lambda X: ((X-ae.predict(X))**2).mean(1)
res={}
for k,f in out.items():
    res[k+'_val']=f(va)
    for i,X in enumerate(c.TEST): res[f'{k}_t{i}']=f(X)
np.savez_compressed(f'base_s{seed}.npz',**res); print('ok',pca.n_components_)
