"""Supplementary zero-width convention check and local timing replay."""
import csv,json,platform,sys
from pathlib import Path
from itertools import product
from random import Random
from statistics import median
from time import perf_counter
import numpy as np
from range_v15 import common,prefix_dp
P=Path(__file__).resolve().parent

def collapse():
    rng=np.random.default_rng(2026121517); rows=[]
    for s,ratio,t in product([2.**-7,2.**-3,1.],[-.125,0,2.**-12,2.**-8,2.**-4],range(40)):
        w=s*ratio; L=np.array([0,s-w]); U=L+s
        a=L[:,None]+s*rng.uniform(0,1,(2,35)); a[:,0]=L; a[:,1]=U
        x=np.concatenate([a,np.full((1,35),s-w/2)]); xp=x.copy(); xp[1]-=s*2.**-14
        if ratio!=0:continue
        for f,c,name in [(0,1,'zero_one'),(0,.5,'zero_half'),(0,0,'zero_zero'),(.02,1,'floor_0.020')]:
            def transform(v):
                lo=np.median(v.min(1)); hi=np.median(v.max(1)); den=max(hi-lo,f)
                return np.clip((v[0]-lo)/den,0,1) if den else np.full(35,c)
            drift=float(np.abs(transform(x)-transform(xp)).mean())
            rows.append(dict(scale=s,trial=t,method=name,drift=drift))
    assert len(rows)==480
    with (P/'final_collapse_conventions.csv').open('w',newline='',encoding='utf-8') as fp:
        writer=csv.DictWriter(fp,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    return {m:float(np.mean([r['drift'] for r in rows if r['method']==m])) for m in ['zero_one','zero_half','zero_zero','floor_0.020']}

def timing():
    rng=Random(2026121515)
    # Advance exactly as the random-regression portion of range_v15.verify().
    for k in [3,4,5,8,12,17,32,65,128]:
        for _ in range(300):
            b=rng.randrange((k-1)//2+1); [rng.choices(range(-10000,10001),k=2) for i in range(k-b)]
    rows=[]
    for k in [32,128,512,1024]:
        b=(k-1)//2; profiles=[[tuple(sorted(rng.choices(range(-10**8,10**8),k=2))) for i in range(k-b)] for _ in range(10)]
        times=[]
        for f in (prefix_dp,common):
            elapsed=[]
            for r in profiles:
                t=perf_counter(); f(r,b); elapsed.append((perf_counter()-t)*1000)
            times.append(median(elapsed))
        rows.append(dict(K=k,b=b,profiles=10,dp_ms=times[0],scan_ms=times[1],ratio=times[0]/times[1]))
    cpu=platform.processor()
    try:cpu=next(s.split(':',1)[1].strip() for s in Path('/proc/cpuinfo').read_text().splitlines() if s.startswith('model name'))
    except (OSError,StopIteration):pass
    return dict(python=sys.version,platform=platform.platform(),cpu=cpu,timer='time.perf_counter',timing=rows)
if __name__=='__main__':
    print(collapse())
    result=timing();(P/'final_timing_environment.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print(result)
