from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=Path(__file__).parent
M=['Global min–max','Median extrema','Regularized median','Pooled quantiles','Median local quantiles']
cal=pd.read_csv(P/'synthetic_calibration.csv').groupby('floor').loss.mean();f=float(cal.idxmin())
a=pd.read_csv(P/'synthetic_test.csv');g=a[a.aggregation=='Adaptive'].groupby(['regime','method']).mean(numeric_only=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False});fig,ax=plt.subplots(figsize=(7.2,2.8));ax.plot(cal.index,cal.values,'o-',color='#314d61',lw=1.7);ax.scatter([f],[cal.loc[f]],s=85,facecolors='white',edgecolors='#287d70',linewidth=2,zorder=4);ax.set_xscale('log');ax.set_xticks(cal.index,labels=[f'{v:.3f}' for v in cal.index]);ax.set_xlabel('Range floor (raw units)');ax.set_ylabel('Calibration loss');ax.grid(axis='y',alpha=.25);ax.annotate(f'Selected: {f:.3f}',(f,cal.loc[f]),xytext=(-12,14),textcoords='offset points',ha='right',color='#287d70');fig.tight_layout();fig.savefig(P/'figure2_v13.png',dpi=600);plt.close(fig)
fig,ax=plt.subplots(figsize=(7.2,3.25));arr=np.array([[g.loc[(r,m),'regret'] for r in range(3)] for m in M]);im=ax.imshow(arr,cmap='Blues',aspect='auto',vmin=0);ax.set_xticks(range(3),['Clean','Minority\nreplaced','Half or more\nreplaced']);ax.set_yticks(range(5),M);ax.tick_params(length=0);[sp.set_visible(False) for sp in ax.spines.values()];
for i in range(5):
 for j in range(3):ax.text(j,i,f'{arr[i,j]:.4f}',ha='center',va='center',color='white' if arr[i,j]>arr.max()*.58 else '#172a3a')
fig.colorbar(im,ax=ax,label='Utility loss',fraction=.045,pad=.03);fig.tight_layout();fig.savefig(P/'figure3_v13.png',dpi=600);plt.close(fig)
