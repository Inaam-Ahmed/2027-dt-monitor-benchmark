import numpy as np, sys, time, json, os, common as c
from sklearn.ensemble import IsolationForest
from sklearn.decomposition import PCA
from sklearn.neural_network import MLPRegressor
seed=int(sys.argv[1]); OUT=sys.argv[2]; os.makedirs(OUT,exist_ok=True); rng=np.random.default_rng(seed)
tr=[];va=[]
for X in c.TRAIN:
    n=len(X); cut=int(n*0.9); tr.append(X[:cut]); va.append(X[cut+60:])
tr=np.concatenate(tr); va=np.concatenate(va)
sub=tr[rng.choice(len(tr),100000,replace=False)]
meta={}; res={}
def run(name,fit,score):
    t=time.time(); mdl=fit(); meta[name]={'train_s':time.time()-t}
    f=lambda X: score(mdl,X)
    res[name+'_val']=f(va)
    for i,X in enumerate(c.TEST): res[f'{name}_t{i}']=f(X)
    x=c.TEST[0]; [f(x[i:i+1]) for i in range(20)]; t=time.perf_counter()
    for i in range(300): f(x[i:i+1])
    meta[name]['lat_ms']=(time.perf_counter()-t)/300*1e3
run('iforest',lambda: IsolationForest(n_estimators=200,random_state=seed,n_jobs=1).fit(sub), lambda m,X:-m.score_samples(X))
run('pca',lambda: PCA(0.99,random_state=seed).fit(sub), lambda m,X:((X-m.inverse_transform(m.transform(X)))**2).mean(1))
run('ae',lambda: MLPRegressor(hidden_layer_sizes=(32,8,32),max_iter=30,random_state=seed).fit(sub,sub), lambda m,X:((X-m.predict(X))**2).mean(1))
np.savez_compressed(f'{OUT}/base_s{seed}.npz',**res); json.dump(meta,open(f'{OUT}/meta_base_s{seed}.json','w'))
print('ok',seed,{k:{a:round(b,3) for a,b in v.items()} for k,v in meta.items()})
