"""Plot the verified magnitude-sweep summary as an editable vector PDF."""
from pathlib import Path
import pandas as pd,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import sys
p=Path(sys.argv[1]);out=Path(sys.argv[2]);out.mkdir(parents=True,exist_ok=True)
d=pd.read_csv(p); M=sorted(d.M.unique()); x=list(range(len(M)))
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#555','axes.linewidth':.6,'pdf.fonttype':42})
sty=[('Regularized median','#1f5f9e','o','-',2),('Trimmed min-max','#c8641b','s','-',1.8),('Global min-max','#777777','^','--',1.4),('Pooled quantiles','#4f8f5b','D',':',1.6)]
fig,ax=plt.subplots(1,2,figsize=(7.4,3.5),sharey=True)
for a,pat,title in zip(ax,['one criterion','all criteria'],['(a) One criterion','(b) All criteria']):
 for name,c,k,l,w in sty:
  z=d[(d.pattern==pat)&(d.method==name)].set_index('M').loc[M].retained*100
  a.plot(x,z,linestyle=l,marker=k,color=c,lw=w,ms=4.3,label=name.replace('-','–'))
 a.set_xticks(x,M);a.set_title(title,loc='left',fontsize=10);a.set_xlabel('Shift (discrete multiples of span)');a.grid(axis='y',color='#e5e5e5',lw=.5);a.set_ylim(20,100)
ax[0].set_ylabel('Reference-choice retention (%)')
fig.legend(*ax[0].get_legend_handles_labels(),loc='lower center',ncol=2,frameon=False,fontsize=9)
fig.tight_layout(rect=(0,.14,1,1))
fig.savefig(out/'Figure_2.png',dpi=600,bbox_inches='tight');fig.savefig(out/'Figure_2.pdf',bbox_inches='tight')
