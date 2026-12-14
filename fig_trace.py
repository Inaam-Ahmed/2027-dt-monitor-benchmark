import numpy as np, common as c, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
matplotlib.rcParams['pdf.fonttype']=42; matplotlib.rcParams['ps.fonttype']=42
from evalall import zres
K=10;Q=0.999
import sys
zv,zt=zres(sys.argv[1]); thr=np.quantile(c.smooth(zv.mean(1),K),Q)
f=1; s=c.smooth(zt[f].mean(1),K)/thr; y=c.YT[f]
a,b=8900,10500; t=np.arange(a,b)-a
# per-subprocess residual
proc=c.PROC; g=[c.smooth(zt[f][:,proc==k].mean(1),K) for k in (1,2,3,4)]
plt.rcParams.update({'font.size':9.5,'font.family':'serif','font.serif':['STIXGeneral','DejaVu Serif'],'mathtext.fontset':'stix'})
fig,ax=plt.subplots(2,1,figsize=(3.5,2.9),sharex=True,gridspec_kw={'height_ratios':[1.3,1]})
on=np.where(y[a:b,0]==1)[0]; ax[0].axvspan(on[0],on[-1],color='0.85',lw=0,label='attack (label)')
ax[0].semilogy(t,np.maximum(s[a:b],1e-2),color='#1f4e79',lw=1.0,label=r'twin score $s_t/\tau$')
ax[0].axhline(1,color='#b22222',ls='--',lw=0.8,label=r'threshold ($s_t=\tau$)')
ax[0].set_ylabel('Score ratio'); ax[0].set_ylim(1e-2,1e8); ax[0].legend(loc='upper left',fontsize=7.5,frameon=False,ncol=2,handlelength=1.4,columnspacing=0.8)
cols=['#1f4e79','#c55a11','#548235','#7030a0']
for k in range(4): ax[1].semilogy(t,np.maximum(g[k][a:b],1e-2),color=cols[k],lw=0.9,label=f'P{k+1}')
ax[1].axvspan(on[0],on[-1],color='0.85',lw=0)
ax[1].set_ylabel(r'Mean $z^2$'); ax[1].set_xlabel('Time in segment (s)'); ax[1].set_ylim(1e-2,1e8); ax[1].legend(fontsize=7.5,ncol=4,frameon=False,loc='upper left',handlelength=1.2,columnspacing=0.8)
fig.tight_layout(pad=0.3); fig.savefig(sys.argv[2]+'.pdf'); fig.savefig(sys.argv[2]+'.png',dpi=600); print('ok', y[a:b,1:].any(0))
