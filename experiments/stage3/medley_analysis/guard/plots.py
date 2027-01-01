"""Aggregate-only figures; no patient-level marks."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from pathlib import Path
p=Path('../results/track')
plt.rcParams.update({'font.size':9,'font.family':'DejaVu Sans','svg.fonttype':'none',
                     'axes.spines.right':False,'axes.spines.top':False,'axes.spines.left':False})
navy='#17324D'
teal='#007D73'
amber='#BF581B'
def save(fig,name):
    fig.savefig(p/(name+'.svg'),bbox_inches='tight')
    fig.savefig(p/(name+'.png'),bbox_inches='tight',dpi=320)
    plt.close(fig)
def style(ax,title,xtitle):
    ax.set_title(title,loc='left',color=navy,weight='bold',pad=14,fontsize=11)
    ax.axvline(0,color='#909BA4',lw=.8,zorder=0)
    ax.tick_params(axis='y',length=0,pad=7)
    ax.set_xlabel(xtitle)
    ax.grid(axis='x',color='#D7DDE4',lw=.5)
    ax.set_axisbelow(True)
a=pd.read_csv(p/'E06.csv').query("group=='all' and target!='abs_correction'")
keys=['delta_rel','theta_rel','alpha_rel','beta_rel','theta_alpha','slow_fast','alpha_peak','entropy']
labels=['Relative delta','Relative theta','Relative alpha','Relative beta','Theta / alpha','Slow / fast','Alpha peak','Spectral entropy']
fig,axes=plt.subplots(1,2,figsize=(10,4.3),layout='constrained')
for i,(k,label) in enumerate(zip(['MoCA','residual','correction','gain'],['MoCA','Clinical residual','Correction','Error reduction'])):
    d=a[a.target==k].set_index('feature').loc[keys]
    axes[0].scatter(d.rho,-np.arange(8)+(.18-.12*i),s=18,color=[navy,amber,teal,'#9667AC'][i],label=label)
axes[0].set_yticks(-np.arange(8),labels)
axes[0].set_xlim(-1,1)
axes[0].legend(ncol=2,loc='upper center',bbox_to_anchor=(.5,-.19),frameon=False,fontsize=8)
style(axes[0],'A   Spectral associations','Spearman correlation')
pr=pd.read_csv(p/'E07.csv').query("group=='all'")
for k,c in [('ridge_full',teal),('ridge_pc32',navy),('ridge_random',amber)]:
    d=pr[pr.model==k].set_index('feature').loc[keys]
    axes[1].scatter(d.r2,-np.arange(8),color=c,label=k.replace('ridge_',''),s=24)
axes[1].set_yticks(-np.arange(8),labels)
axes[1].legend(ncol=3,loc='upper center',bbox_to_anchor=(.5,-.19),frameon=False)
style(axes[1],'B   Decoding from LEAD','Out-of-fold Ridge probe R²')
save(fig,'spectral_probe')
fig,axes=plt.subplots(1,2,figsize=(10,6),layout='constrained')
d=pd.read_csv(p/'E08.csv').query("group=='all'").sort_values('drop')
for k,shift,c,label in [('drop',.14,navy,'Refit'),('perm',-.14,teal,'Permutation')]:
    axes[0].errorbar(d[k],np.arange(20)+shift,xerr=[d[k]-d[k+'_lo'],d[k+'_hi']-d[k]],color=c,fmt='o',ms=3,lw=1,label=label)
axes[0].set_yticks(range(20),d.channel)
axes[0].legend(ncol=2,loc='upper center',bbox_to_anchor=(.5,-.12),frameon=False)
style(axes[0],'A   LEAD channel blocks','MAE increase after perturbation (95% CI)')
d=pd.read_csv(p/'E10.csv').query("group=='all' and base=='clinical'").set_index('model')
names=['spectral_res','residual','both','p32_spectral','p32_lead','p32_both','mean']
d=d.loc[names]
axes[1].errorbar(d.gain,-np.arange(len(d)),xerr=[d.gain-d.lo,d.hi-d.gain],color=teal,fmt='o',lw=1.5)
axes[1].set_yticks(-np.arange(len(d)),['Spectral','LEAD','Both','Spectral PC32','LEAD PC32','Both PC32','Mean EEG'])
style(axes[1],'B   Residual models','MAE reduction vs clinical anchor (95% CI)')
save(fig,'channels_fusion')
