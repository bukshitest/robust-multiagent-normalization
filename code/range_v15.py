"""Exact range minimization. Integer or Fraction inputs; return doubled width."""
from collections import Counter
from itertools import combinations_with_replacement as cw, accumulate
from random import Random
from time import perf_counter
from statistics import median
import json
from pathlib import Path

def segments(r):
    lo=Counter(l for l,u in r); hi=Counter(u for l,u in r)
    z=sorted(lo.keys()|hi.keys()); A=B=0
    out=[]
    for x,y in zip(z,z[1:]):
        A+=lo[x]; B+=hi[x]; out.append((x,y,A,B))
    return z,out

def g(x,k): return int(x>=(k+1)//2)+int(x>=k//2+1)

def common(r,b):
    z, seg=segments(r); k=len(r)+b
    total=0; cut=z[-1]
    for x,y,A,B in seg:
        f0=g(A,k)-g(B,k); fb=g(A+b,k)-g(B+b,k)
        total+=(y-x)*min(f0,fb)
        if fb<f0 and cut==z[-1]: cut=x
    return total,cut

def prefix_dp(r,b):
    z,seg=segments(r); k=len(r)+b; states=[0]*(b+1)
    for x,y,A,B in seg:
        states=[v+(y-x)*(g(A+c,k)-g(B+c,k)) for c,v in enumerate(accumulate(states,min))]
    return min(states)

def med2(vals):
    a=sorted(vals); return a[(len(a)-1)//2]+a[len(a)//2]

def width(r,points):
    return med2([u for l,u in r]+list(points))-med2([l for l,u in r]+list(points))

def verify():
    I=list(cw(range(4),2)); n=pts=0
    for k in range(3,8):
        for b in range(1,(k-1)//2+1):
            for r in cw(I,k-b):
                z,_=segments(r); ps=list(cw(z,b)); n+=1;pts+=len(ps)
                d,p=common(r,b)
                assert d==prefix_dp(r,b)==width(r,[p]*b)==min(width(r,q) for q in ps)
    rng=Random(2026121515); random_n=0
    for k in [3,4,5,8,12,17,32,65,128]:
        for _ in range(300):
            b=rng.randrange((k-1)//2+1);r=[tuple(sorted(rng.choices(range(-10000,10001),k=2))) for i in range(k-b)]
            d,p=common(r,b);assert d==prefix_dp(r,b)==width(r,[p]*b);random_n+=1
    print('verification',n,pts,random_n,flush=True)
    rows=[]
    for k in [32,128,512,1024]:
        b=(k-1)//2; profiles=[[tuple(sorted(rng.choices(range(-10**8,10**8),k=2))) for i in range(k-b)] for _ in range(10)]
        times=[]
        for f in (prefix_dp,common):
            elapsed=[]
            for r in profiles:
                t=perf_counter();f(r,b);elapsed.append((perf_counter()-t)*1000)
            times.append(median(elapsed))
        rows.append(dict(K=k,b=b,profiles=10,dp_ms=times[0],scan_ms=times[1],ratio=times[0]/times[1]))
    result=dict(configurations=n,point_multisets=pts,random_configurations=random_n,timing=rows)
    Path(__file__).with_name('range_v15_results.json').write_text(json.dumps(result,indent=2));print(result,flush=True)
if __name__=='__main__':verify()
