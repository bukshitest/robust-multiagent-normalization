"""Binary64 guarded protocol. Exact mathematical operator remains unchanged."""
import numpy as np
from fractions import Fraction
from pathlib import Path
import json
from reproduce import local_reports, direct
from itertools import product
from copy import deepcopy

def safe_median(x):
    a=np.sort(np.asarray(x,dtype=np.float64),axis=0); k=len(a)
    if k%2: return a[k//2].copy()
    l,u=a[k//2-1],a[k//2]
    with np.errstate(over='ignore',under='ignore'):
        s=l+u
        return np.where(np.isfinite(s),s/2,l/2+u/2)

def coordinator(reports,k,j,floor,cycle='cycle-001',schema='schema-001'):
    f=np.asarray(floor,dtype=np.float64)
    if k<1 or j<1 or f.shape!=(j,) or not np.isfinite(f).all() or np.any(f<=0): raise ValueError('floor or dimensions')
    if len(reports)!=k or {r['source'] for r in reports}!=set(range(k)): raise ValueError('roster')
    lo=[];hi=[]
    for r in reports:
        if r['cycle']!=cycle or r['schema']!=schema: raise ValueError('version')
        a,b=np.asarray(r['lower'],float),np.asarray(r['upper'],float)
        if a.shape!=(j,) or b.shape!=(j,) or not np.isfinite(a).all() or not np.isfinite(b).all() or np.any(a>b): raise ValueError('endpoints')
        lo.append(a);hi.append(b)
    l,u=safe_median(lo),safe_median(hi)
    with np.errstate(over='ignore'):
        d=np.maximum(u-l,f)
    if not np.isfinite(l).all() or not np.isfinite(d).all() or np.any(d<=0): raise ValueError('unrepresentable common scale')
    return l,d

def normalize(x,l,d,cost=()):
    x,l,d=map(lambda a:np.asarray(a,dtype=np.float64),(x,l,d))
    if not np.isfinite(x).all() or not np.isfinite(l).all() or not np.isfinite(d).all() or np.any(d<=0): raise ValueError('invalid local scale or scores')
    # A difference or quotient that overflows has the correct clipping sign.
    with np.errstate(over='ignore',under='ignore'):
        y=np.clip((x-l)/d,0,1)
    y[...,list(cost)]=1-y[...,list(cost)]
    if not np.isfinite(y).all(): raise ValueError('invalid normalized scores')
    return y

def verify():
    rng=np.random.default_rng(20261215);maxerr=0.;ncase=0
    for k,n,t in product([3,4,7,12,32],[2,35,100],range(40)):
        x=rng.normal(size=(k,n,3));mode=t%4
        if mode==1:x[0,0,:]+=1e4
        if mode==2:x[:,:,0]*=1e-7
        if mode==3:x[:,:,0]=.125
        f=np.array([.02,.04,.03]);r=local_reports(x);rng.shuffle(r)
        l,d=coordinator(r,k,3,f);y=normalize(x,l,d,[1]);z=direct(x,f,[1]);maxerr=max(maxerr,float(np.max(np.abs(y-z))));ncase+=1
        a=2.**rng.integers(-3,4,size=3);b=rng.uniform(-2,2,size=3)
    assert maxerr==0
    # IEEE 754 edge cases, exact rational references for each midpoint.
    tiny=np.nextafter(0.,1.);M=np.finfo(float).max
    vals=[-M,-1e308,-1.,-tiny,0.,tiny,1.,1e308,M];pairs=0
    for a,b in product(vals,repeat=2):
        exact=float((Fraction(float(a))+Fraction(float(b)))/2)
        assert safe_median([[a],[b]])[0]==exact;pairs+=1
    # Constant huge scales stay finite; opposite extremes rejected if width overflows.
    for c in [1e308,-1e308,M,-M,tiny]:
        x=np.full((4,2,1),c);l,d=coordinator(local_reports(x),4,1,[tiny]);assert np.all(normalize(x,l,d)==0)
    for l,d,x,expected in [(-M,1.,M,1.),(M,1.,-M,0.),(0.,tiny,1.,1.),(0.,tiny,-1.,0.)]:
        assert normalize([[x]],[l],[d])[0,0]==expected
    x=np.tile(np.array([[-M],[M]])[None],(4,1,1))
    try:coordinator(local_reports(x),4,1,[1.])
    except ValueError:pass
    else:raise AssertionError('overflow not rejected')
    r=local_reports(np.zeros((3,2,3)));f=[.02]*3;variants=[(r[:-1],f),([r[0],r[0],r[2]],f)]
    for field,val in [('cycle','bad'),('schema','bad'),('lower',[float('nan'),0,0]),('lower',[1,0,0]),('upper',[0,0])]:
        q=deepcopy(r);q[0][field]=val;variants.append((q,f))
    variants.append((r,[0,.02,.02]))
    for q,ff in variants:
        try:coordinator(q,3,3,ff)
        except ValueError:pass
        else:raise AssertionError('invalid report accepted')
    out=dict(ordinary_profiles=ncase,max_difference=maxerr,exact_midpoint_cases=pairs,large_constant_cases=5,saturation_cases=4,unrepresentable_scale_rejections=1,invalid_report_rejections=len(variants))
    Path(__file__).with_name('numeric_v15_results.json').write_text(json.dumps(out,indent=2));print(out)
if __name__=='__main__':verify()
