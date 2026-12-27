"""Section 6.12: contamination-magnitude sweep, one minority source set, frozen parameters."""
import numpy as np,pandas as pd
from synthetic import gen,winner
from panels import scales,nz,win,NAMES
rng=np.random.default_rng(2026122402);rows=[]
for K in (3,4,7,12):
  for h in ('low','high'):
    for t in range(120):
      z,a,_,_=gen(rng,K,0,'wide',h,'shift');span=np.array([.5,.5,1.]);b=(K-1)//2;bad=rng.choice(K,b,replace=False);g=np.setdiff1d(np.arange(K),bad);sg=rng.choice([-1,1],3);cj=rng.integers(3)
      ref,u=winner(z)
      for pat in ('all criteria','one criterion'):
        for M in (0,2,5,10,30,100,1000):
          x=a.copy();s=sg*M*span
          if pat=='one criterion': s=s*(np.arange(3)==cj)
          x[bad]+=s;sc=scales(x,1.)
          for m in range(9):
            y=nz(x,sc[m]);c=win(y.mean(0));rows.append((K,h,t,pat,M,NAMES[m],np.abs(y[g]-z).mean(),c==ref,u[ref]-u[c]))
df=pd.DataFrame(rows,columns='K heter trial pattern M method mae retained regret'.split());df.to_csv('magnitude.csv',index=False)
for q in ('mae','retained','regret'): print(q);print(df.pivot_table(index=['pattern','method'],columns='M',values=q,sort=False).round(4).to_string())
