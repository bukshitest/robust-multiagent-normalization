from itertools import combinations,combinations_with_replacement as cw
from fractions import Fraction as F
from pathlib import Path
import json,pandas as pd
from exact_regression import dp,pair,corners,score
P=Path(__file__).parent
I=tuple(cw(range(3),2))
def audit():
 counts=dict(profiles=0,subsets=0,replacement_cases=0,score_checks=0)
 for k in range(3,7):
  for b in range(1,(k-1)//2+1):
   subs=list(combinations(range(k),k-b));ts=list(cw(I,b))
   for obs in cw(I,k):
    counts['profiles']+=1; counts['subsets']+=len(subs);counts['replacement_cases']+=len(subs)*len(ts)
    mins=[];maxs=[];ps=set();cs=[]
    for ix in subs:
     r=tuple(obs[i] for i in ix);d,w=dp(r,b);l,h=pair(r,w);assert h-l==d
     l0,h0,l1,h1=corners(r,b);mins.append(d);maxs.append(h1-l0);cs.append((l0,h0,l1,h1));ps.update(pair(r,t) for t in ts)
    assert min(mins)==min(h-l for l,h in ps);assert max(maxs)==max(h-l for l,h in ps)
    for y in (0,1,2,3,4):
     for floor in (1,2,4):
      v=[score(y,l,h,floor) for l,h in ps]
      assert min(v)==min(score(y,l1,h1,floor) for l0,h0,l1,h1 in cs)
      assert max(v)==max(score(y,l0,h0,floor) for l0,h0,l1,h1 in cs)
      counts['score_checks']+=1
 return counts
if __name__=='__main__':
 c=audit();(P/'unknown_set_results.json').write_text(json.dumps(c,indent=2));print(c)
 p=pd.read_csv(P/'synthetic_test.csv');p=p[p.aggregation=='Adaptive'];a=p[p.method=='Regularized median'].set_index(['cell','trial']).sort_index();b=p[p.method=='Median extrema'].set_index(['cell','trial']).sort_index();d=a[['mae','retained','regret']]-b[['mae','retained','regret']];d['regime']=a.regime;d['active']=a.activation>0;assert not d.loc[~d.active,['mae','retained','regret']].to_numpy().any();d.groupby(['regime','active']).agg(n=('mae','size'),mae_delta=('mae','mean'),retention_delta=('retained','mean'),regret_delta=('regret','mean')).to_csv(P/'floor_activation_ablation.csv');print(pd.read_csv(P/'floor_activation_ablation.csv').to_string(index=False))
