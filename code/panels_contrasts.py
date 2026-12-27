"""Paired bootstrap contrasts for Section 6.13 (reads panels.csv.gz)."""
import pandas as pd,numpy as np
d=pd.read_csv('panels.csv.gz');rng=np.random.default_rng(2026122403)
R='Regularized median';out=[]
for c in d.condition.unique():
  for ds in d.dataset.unique():
    s=d[(d.condition==c)&(d.dataset==ds)]
    b=s[s.method==R].set_index(['K','trial']).sort_index()
    for o in ('Trimmed min-max','Global min-max','Median extrema','Pooled quantiles'):
      a=s[s.method==o].set_index(['K','trial']).sort_index();r=dict(cond=c,ds=ds,vs=o,n=len(b))
      for m in ('mae','retained','regret'):
        x=(b[m].astype(float)-a[m].astype(float)).to_numpy().reshape(-1,2000);bs=np.mean([x[k][rng.integers(2000,size=(2000,2000))].mean(1) for k in range(len(x))],0);q=np.quantile(bs,[.025,.975]);r[m]='%.4f [%.4f,%.4f]'%(x.mean(),*q)
      out.append(r)
o=pd.DataFrame(out);o.to_csv('panels_contrasts.csv',index=False);pd.set_option('display.width',220);print(o.to_string())
