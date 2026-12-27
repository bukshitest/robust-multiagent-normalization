"""Figure 6: decision quality as contamination magnitude grows."""
import pandas as pd,matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8.5,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#555','axes.linewidth':.6})
d=pd.read_csv('magnitude.csv');M=sorted(d.M.unique());x=range(len(M))
sty=[('Regularized median','#1f5f9e','o','-',2.2),('Trimmed min-max','#c8641b','s','-',1.8),('Global min-max','#777777','^','--',1.4),('Pooled quantiles','#4f8f5b','D',':',1.6)]
fig,ax=plt.subplots(1,2,figsize=(6.6,3.1),sharey=True)
for a,p,t in zip(ax,['one criterion','all criteria'],['(a) Shift in one criterion','(b) Same relative shift in all criteria']):
    for m,c,k,l,w in sty:a.plot(x,[100*d[(d.pattern==p)&(d.method==m)&(d.M==q)].retained.mean() for q in M],l,marker=k,color=c,lw=w,ms=4.5,label=m.replace('-','–'))
    a.set_xticks(list(x));a.set_xticklabels(M);a.set_title(t,loc='left',fontsize=9);a.set_xlabel('Shift magnitude (multiples of the span)');a.grid(axis='y',color='#e5e5e5',lw=.5);a.set_ylim(20,102)
ax[0].set_ylabel('Reference-choice retention (%)');fig.legend(*ax[0].get_legend_handles_labels(),loc='lower center',ncol=4,frameon=False,fontsize=8);fig.tight_layout(rect=(0,.07,1,1));fig.savefig('figure_6.png',dpi=400)
