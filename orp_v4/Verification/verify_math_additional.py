"""Independent deterministic checks of stated bounds, separate from the proofs."""
import sys,json,pathlib,numpy as np
from itertools import combinations_with_replacement as cw
repo=pathlib.Path(sys.argv[1]);out=pathlib.Path(sys.argv[2])
sys.path.insert(0,str(repo/'code'))
from range_v15 import common
rng=np.random.default_rng(20261228); I=list(cw(range(4),2));strict=0;cases=0
for k in range(3,8):
 for b in range(1,(k-1)//2+1):
  r1,r2=(k-1)//2,k//2
  for r in cw(I,k-b):
   L=sorted(x[0] for x in r);H=sorted(x[1] for x in r)
   lower=max(0,H[r1-b]+H[r2-b]-L[r1]-L[r2])
   d,p=common(r,b);assert d>=lower
   strict+=d>lower;cases+=1
assert strict==550,(cases,strict)
# Sensitivity (Proposition 5), vectorized, ordered endpoint pairs.
n=200000
L=rng.normal(size=n);H=L+rng.exponential(size=n);L2=rng.normal(size=n);H2=L2+rng.exponential(size=n)
y=rng.normal(size=n);y2=rng.normal(size=n);tau=rng.uniform(.001,2,size=n)
N=lambda y,L,H,t:np.clip((y-L)/np.maximum(H-L,t),0,1)
e=np.maximum(abs(L-L2),abs(H-H2));a=abs(y-y2);D=np.maximum(H-L,tau);D2=np.maximum(H2-L2,tau)
assert np.all(abs(N(y,L,H,tau)-N(y2,L2,H2,tau))<=np.minimum(1,(a+e)/np.maximum(D,D2))+1e-12)
# Exact distortion at y=H.
assert np.max(abs((1-N(H,L,H,tau))-np.maximum(0,1-(H-L)/tau)))<1e-12
# Exact bounds and floor feasibility; odd and even counts, random endpoint replacements including extrema.
checks=0;score_checks=0;floor_checks=0
for k in [3,4,5,6,7,8,12]:
 for b in range(1,(k-1)//2+1):
  h=k-b; reps=400;lo=rng.normal(size=(reps,h));up=lo+rng.exponential(size=(reps,h))
  ls=np.sort(lo,axis=1);us=np.sort(up,axis=1);i,j=(k-1)//2,k//2
  Llo=(ls[:,i-b]+ls[:,j-b])/2;Lhi=(ls[:,i]+ls[:,j])/2;Hlo=(us[:,i-b]+us[:,j-b])/2;Hhi=(us[:,i]+us[:,j])/2
  tau=rng.uniform(.01,4,reps);y=rng.uniform(lo[:,0],up[:,0]);x=rng.normal(size=(reps,b));z=x+rng.exponential(size=(reps,b))
  lm=np.median(np.concatenate([lo,x],axis=1),axis=1);hm=np.median(np.concatenate([up,z],axis=1),axis=1);checks+=reps
  assert np.all((lm>=Llo-1e-12)&(lm<=Lhi+1e-12)&(hm>=Hlo-1e-12)&(hm<=Hhi+1e-12))
  low=N(y,Lhi,Hhi,tau);high=N(y,Llo,Hlo,tau);val=N(y,lm,hm,tau);assert np.all((val>=low-1e-12)&(val<=high+1e-12));score_checks+=reps
  # Compare analytic feasibility to exact extremal scores, including boundary cases 0 and 1.
  l=rng.uniform(0,1,reps);u=rng.uniform(l,1);l[:20]=0;u[20:40]=1;l[40:60]=0;u[40:60]=0
  v=y-Llo;w=y-Lhi;dlo=Hlo-Llo;dhi=Hhi-Lhi
  feasible=( (l==0)| (w>=l*dhi) ) & ( (u==1)|((u==0)&(v<=0))|((u>0)&(u<1)) )
  lb=np.where((u>0)&(u<1)&(v>u*dlo),v/np.where(u>0,u,1),0)
  ub=np.where(l>0,w/np.where(l>0,l,1),np.inf)
  feasible=feasible&(tau>=lb)&(tau<=ub)
  actual=(low>=l-1e-12)&(high<=u+1e-12);assert np.array_equal(feasible,actual);floor_checks+=reps
res={'exact_interval_configurations':cases,'strict_lower_bounds':strict,'sensitivity_cases':n,'score_checks':score_checks,'floor_checks':floor_checks,'endpoint_checks':checks,'violations':0}
(out/'additional_math_checks.json').write_text(json.dumps(res,indent=2));print(res)
