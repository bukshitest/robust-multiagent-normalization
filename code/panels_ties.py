"""Section 6.13: are choice changes under a tiny translation caused by ties?"""
import numpy as np
from panels import *
X,lo,hi,Ks=data()['Chocolates'];rng=np.random.default_rng(7);ch=tie=0;T=6000
for K in Ks:
  for t in range(2000):
    p=rng.permutation(len(X));cj=rng.choice(14,3,replace=False);x=X[p[:K]][:,:,cj];w=x.copy();w[rng.integers(K)]+=rng.choice([-1,1])*2.**-14*10
    F=nz(x,scales(x,10)[2]).mean(0);G=nz(w,scales(w,10)[2]).mean(0)
    if win(F)!=win(G):
      ch+=1;s=np.sort((W*(F.max(0)-F)).max(1));tie+=s[1]-s[0]<1e-9
print(ch/T,ch,tie)
