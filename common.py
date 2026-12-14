import numpy as np, re
import os
D=np.load(os.environ.get('HAI_NPZ','hai.npz'), allow_pickle=False)
FEAT=list(D['feat'])
def is_input(n):
    s=n.split('_',1)[1]
    if n.startswith('P1_B'): return True
    if re.fullmatch(r'(FCV0\dD|LCV01D|PCV0\dD)',s): return True
    if n in ('P3_LCP01D','P3_LCV01D','P4_LD','P4_HT_LD','P4_HT_PS','P4_ST_LD','P4_ST_PS','P2_CO_rpm',
             # tags present only in later HAI releases (set-points, demands, controller outputs, operator buttons/switches)
             'P1_PP04SP','P1_PP04','P2_AutoGO','P2_AutoSD','P2_MASW','P2_ManualGO','P2_ManualSD','P2_SCO','P3_LH01','P3_LL01'): return True
    return False
UI=[i for i,n in enumerate(FEAT) if is_input(n)]
YI=[i for i,n in enumerate(FEAT) if not is_input(n)]
PROC=np.array([int(FEAT[i][1]) for i in YI])  # subprocess id of each output
NTR=sum(1 for k in D.files if k.startswith('train')); NTE=sum(1 for k in D.files if k.startswith('test'))
TRAIN=[D[f'train{i}'] for i in range(NTR)]
TEST=[D[f'test{i}'] for i in range(NTE)]
YT=[D[f'ytest{i}'] for i in range(NTE)]
def ranges(a):
    a=np.concatenate([[0],a.astype(int),[0]]); d=np.diff(a)
    return list(zip(np.where(d==1)[0], np.where(d==-1)[0]-1))
def etapr(y, p, theta_p=0.5, theta_r=0.1):
    """eTaPR with delta=0 (Hwang et al. 2022), reimplemented."""
    A=ranges(y); P=ranges(p)
    if not A or not P: return dict(eTaP=0,eTaR=0,f1=0)
    M=np.zeros((len(A),len(P)))
    ps=np.array([s for s,e in P]); pe=np.array([e for s,e in P])
    for i,(s,e) in enumerate(A):
        ov=np.minimum(e,pe)-np.maximum(s,ps)+1; M[i]=np.clip(ov,0,None)
    al=np.array([e-s+1 for s,e in A],float); pl=np.array([e-s+1 for s,e in P],float)
    while True:
        tr=M.sum(1)/al; ea=np.where((tr<theta_r)&(tr>0))[0]; M[ea]=0
        tp=M.sum(0)/pl; ep=np.where((tp<theta_p)&(tp>0))[0]; M[:,ep]=0
        if len(ea)==0 and len(ep)==0: break
    r=np.minimum(M.sum(1)/al,1); rd=(r>=theta_r).astype(float)
    R=((rd+rd*r)/2).mean()
    q=M.sum(0)/pl; qd=(q>=theta_p).astype(float); w=np.sqrt(pl)
    Pr=(w*(qd+qd*q)/2).sum()/w.sum()
    f=0 if R+Pr==0 else 2*R*Pr/(R+Pr)
    return dict(eTaP=Pr,eTaR=R,f1=f,det=int(rd.sum()),nA=len(A))
def point(y,p):
    tp=((y==1)&(p==1)).sum(); fp=((y==0)&(p==1)).sum(); fn=((y==1)&(p==0)).sum()
    P=tp/max(tp+fp,1); R=tp/max(tp+fn,1); return dict(P=P,R=R,F1=0 if P+R==0 else 2*P*R/(P+R), FPR=fp/max((y==0).sum(),1))
def smooth(s,k):
    c=np.cumsum(np.concatenate([np.zeros(k),s])); out=(c[k:]-c[:-k])/k
    return out  # trailing (causal) moving average, same length as s
