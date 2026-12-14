"""Check common.etapr against the reference eTaPR package (https://github.com/saurf4ng/eTaPR).
Install the reference package yourself (pip install eTaPR-22.6.1-py3-none-any.whl from that repo), then run:
    python validate_etapr.py res_twin_s0_W60.npz
It compares eTaP, eTaR and F1 on the twin's alarms for all five test files and on random alarm streams."""
import sys, numpy as np, common as c, evalall as E  # reference: github.com/saurf4ng/eTaPR
from eTaPR_pkg import etapr as ref
def compare(y,p,tag):
    a=c.etapr(y,p); b=ref.evaluate_w_streams(list(y),list(p),theta_p=0.5,theta_r=0.1,delta=0.0)
    d=max(abs(a['eTaP']-b['eTaP']),abs(a['eTaR']-b['eTaR']),abs(a['f1']-b['f1']))
    print(f"{tag:12s} ours P={a['eTaP']:.4f} R={a['eTaR']:.4f} F1={a['f1']:.4f} | ref P={b['eTaP']:.4f} R={b['eTaR']:.4f} F1={b['f1']:.4f} | max diff {d:.2e}")
    return d
zv,zt=E.zres(sys.argv[1]); m,p=E.metr(zv.mean(1),[z.mean(1) for z in zt])
Y=np.concatenate([y[:,0] for y in c.YT]); worst=compare(Y,p,'all files')
off=0
for i,y in enumerate(c.YT):
    n=len(y); worst=max(worst,compare(y[:,0],p[off:off+n],f'test{i+1}')); off+=n
rng=np.random.default_rng(0)
for k in range(5):
    q=(rng.random(len(Y))<0.002).astype(int); q=np.convolve(q,np.ones(30),'same')>0
    worst=max(worst,compare(Y,q.astype(int),f'random{k}'))
print('MAX ABS DIFFERENCE', worst)
