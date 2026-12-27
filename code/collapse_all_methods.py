"""Section 6.10 replay of the collapse test for the nine normalizations of Section 6.6."""
import numpy as np
from decision_stability import *
from panels import scales,nz,win,NAMES
rng=np.random.default_rng(SEED);s=1.;eps=2.**-14
for w in (0,2.**-12,2.**-8):
  ch=np.zeros(9,int)
  for _ in range(DRAWS):
    lat=rng.beta(2,2,(N,2));m=np.empty((3,N,3));a=np.r_[0,s,rng.uniform(0,s,N-2)];rng.shuffle(a);b=np.r_[s-w,2*s-w,rng.uniform(s-w,2*s-w,N-2)];rng.shuffle(b)
    m[0,:,0],m[1,:,0],m[2,:,0]=a,b,s-w/2
    for k in range(3):m[k,:,1:]=lat+rng.normal(0,.004,(N,2))+rng.uniform(-.04,.04,2)
    m[2,:,1:]+=2*rng.choice([-1,1],2);p=m.copy();p[1,:,0]-=eps;A=scales(m,1.);B=scales(p,1.)
    for i in range(9):ch[i]+=win(nz(m,A[i]).mean(0))!=win(nz(p,B[i]).mean(0))
  print(w,dict(zip(NAMES,ch)))
