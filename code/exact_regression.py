from itertools import combinations_with_replacement as cw
from fractions import Fraction as F
from random import Random
from pathlib import Path
import json,numpy as np
I=list(cw(range(4),2)); P=Path(__file__).parent
def med2(x):
 x=sorted(x);return x[(len(x)-1)//2]+x[len(x)//2]
def pair(r,t):return tuple(med2([p[j] for p in r+t]) for j in (0,1))
def corners(r,b):return (*pair(r,((-1,-1),)*b),*pair(r,((4,4),)*b))
def dp(r,b):
 z=sorted({v for p in r for v in p});k=len(r)+b
 def g(x):return int(x>=(k+1)//2)+int(x>=k//2+1)
 states=[(0,())]*(b+1)
 for a,d in zip(z,z[1:]):
  A=sum(l<=a for l,u in r);B=sum(u<=a for l,u in r)
  states=[(v+(d-a)*(g(A+c)-g(B+c)),path+(c,)) for c in range(b+1) for v,path in [min(states[:c+1])]]
 v,path=min(states);counts=(0,)+path+(b,);pts=tuple((p,p) for p,a,d in zip(z,counts,counts[1:]) for _ in range(d-a));return v,pts
def score(y,l,h,t):return max(F(0),min(F(1),F(y-l,max(h-l,t))))
def exhaustive():
 s=dict(reliable=0,replacements=0,odd=0,points=0,strict=0,score_checks=0)
 for k in range(3,8):
  for b in range(1,(k-1)//2+1):
   ts=list(cw(I,b))
   for r in cw(I,k-b):
    s['reliable']+=1;s['replacements']+=len(ts);l0,h0,l1,h1=corners(r,b);ps={pair(r,t) for t in ts}
    assert all(l0<=l<=l1 and h0<=h<=h1 and l<=h for l,h in ps);assert (l0,h0) in ps and (l1,h1) in ps and max(h-l for l,h in ps)==h1-l0
    if k%2:
     assert ps=={(l,h) for l in range(l0,l1+1,2) for h in range(h0,h1+1,2) if l<=h};s['odd']+=1
    z=sorted({v for p in r for v in p});points=list(cw(z,b));s['points']+=len(points)
    d,w=dp(r,b);l,h=pair(r,w);assert h-l==d==min(h-l for l,h in ps)==min(h-l for pp in points for l,h in [pair(r,tuple((x,x) for x in pp))]);s['strict']+=d>max(0,h0-l1)
    for y in (-2,0,1,3,6,8):
     vs=[score(y,l,h,2) for l,h in ps];assert min(vs)==score(y,l1,h1,2) and max(vs)==score(y,l0,h0,2);s['score_checks']+=1
 print('EXACT',s,flush=True);return s
def calibration():
 rng=Random(2026121509);s=dict(configurations=0,replacements=0,floor_checks=0,envelope_checks=0,feasible=0,infeasible=0,positive_lower=0,finite_upper=0,singleton=0)
 for k in range(3,9):
  for trial in range(60):
   b=rng.randint(1,(k-1)//2);r=tuple(rng.choices(I,k=k-b));ts=list(cw(I,b));ps={pair(r,t) for t in ts};l0,h0,l1,h1=corners(r,b);ys=[];targets=[];gen=rng.choice([F(1,2),F(1),F(2),F(4),F(8)])
   for _ in range(3):
    l,h=rng.choice(r);y=rng.randint(2*l,2*h);ys.append(y)
    if trial%3==0:a,c=sorted([F(rng.randint(0,8),8) for _ in range(2)])
    else:
     vs=[score(y,l,h,gen) for l,h in ps];tol=F(rng.randint(0,2),8);a=max(F(0),min(vs)-tol);c=min(F(1),max(vs)+tol)
    targets.append((a,c))
   lo=F(0);hi=None;ok=True
   for y,(a,c) in zip(ys,targets):
    v=y-l0;w=y-l1
    if a>0:
     ok &= w>=a*(h1-l1);z=w/a;hi=z if hi is None else min(hi,z)
    if c==0:ok &= v<=0
    elif c<1 and v>c*(h0-l0):lo=max(lo,v/c)
   feasible=ok and (hi is None or (hi>0 and lo<=hi));s['feasible' if feasible else 'infeasible']+=1
   if feasible:s['positive_lower']+=lo>0;s['finite_upper']+=hi is not None;s['singleton']+=hi==lo
   breaks={F(0),F(1,2),F(2),F(8),gen}
   for l,h in ps:
    breaks.add(F(h-l))
    for y,ac in zip(ys,targets):
     for v in ac:
      if v>0 and y>l:breaks.add(F(y-l)/v)
   q=sorted(breaks);tests=set(q[1:])|{(a+b)/2 for a,b in zip(q,q[1:])}|{q[-1]+1};s['configurations']+=1;s['replacements']+=len(ts)
   for t in tests:
    actual=True
    for y,(a,c) in zip(ys,targets):
     vs=[score(y,l,h,t) for l,h in ps];assert min(vs)==score(y,l1,h1,t) and max(vs)==score(y,l0,h0,t);actual &= min(vs)>=a and max(vs)<=c;s['envelope_checks']+=1
    assert actual==(ok and t>=lo and (hi is None or t<=hi));s['floor_checks']+=1
 print('CALIBRATION',s,flush=True);return s
def floating():
 rng=np.random.default_rng(20261215);n=20000
 l=rng.normal(size=(n,2));h=l+rng.exponential(size=(n,2));y=rng.normal(size=(n,2));t=rng.uniform(.001,2,size=n);d=np.maximum(h-l,t[:,None]);v=np.clip((y-l)/d,0,1);e=np.maximum(abs(l[:,0]-l[:,1]),abs(h[:,0]-h[:,1]));bound=np.minimum(1,(abs(y[:,0]-y[:,1])+e)/d.max(1));ex1=max(0,float(np.max(abs(v[:,0]-v[:,1])-bound)))
 p=rng.dirichlet(np.ones(5),n);dist=rng.uniform(0,1,(n,2,5));eta=rng.uniform(0,50,n);f=rng.uniform(0,.19,n);q=p[:,None,:]*np.exp(-eta[:,None,None]*dist);q/=q.sum(2,keepdims=True);w=(1-5*f[:,None,None])*q+f[:,None,None];omega=np.ptp(-eta[:,None]*(dist[:,1]-dist[:,0]),axis=1);ex2=max(0,float(np.max(.5*abs(w[:,1]-w[:,0]).sum(1)-(1-5*f)*np.tanh(omega/4))));assert max(ex1,ex2)<1e-12
 return dict(perturbation=n,trust=n,excess_perturbation=ex1,excess_trust=ex2)
if __name__=='__main__':
 result=dict(exact=exhaustive(),calibration=calibration(),floating=floating());(P/'exact_results.json').write_text(json.dumps(result,indent=2));print(result,flush=True)
