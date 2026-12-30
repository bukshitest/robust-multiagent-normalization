"""Regression tests for the strict/non-strict distinction and the endpoint scan (Sections 5.5, 6.1 and 7.6).

Writes tie_boundary_checks.json to the current directory. Usage: python check_tie_boundary.py"""
import json
from pathlib import Path
from itertools import combinations
import numpy as np
from exact_choice import criteria, overtakers, potential_competitors, scan_width, choose, scale, shortfall
from decision_robustness import university

def old_width(l,u,b):
    k=len(l)+b
    g=lambda c: int(c >= (k+1)//2)+int(c >= k//2+1)
    z=np.unique(np.r_[l,u]); total=0
    for lo,hi in zip(z,z[1:]):
        a,c=int((l <= lo).sum()),int((u <= lo).sum())
        total += (hi-lo)*min(g(a)-g(c),g(a+b)-g(c+b))
    return total/2

def check():
    # Order A,B,C. B is initially selected; after adversarial report A ties B
    # and wins on the fixed index order, although A cannot strictly overtake B.
    A=np.array([[[0],[1],[0]],[[1],[1],[0]]],float)
    before=np.array([[[0],[1],[0]]],float)
    after=np.array([[[1],[0],[0]]],float)
    w=np.array([1.]);tau=np.array([.5]);cost=np.array([False])
    F0=scale(np.concatenate([A,before]),tau,cost).mean(0)
    F1=scale(np.concatenate([A,after]),tau,cost).mean(0)
    x=choose(F0,w); y=choose(F1,w)
    cs=criteria(A,1,tau,cost,True)
    strict=set(overtakers(cs,w,x)); possible=potential_competitors(cs,w,x)
    assert x==1 and y==0 and shortfall(F1,w)[x]==shortfall(F1,w)[y]
    assert not strict and possible == {y}
    names = ['A', 'B', 'C']
    example_strict = [names[i] for i in sorted(strict)]
    example_possible = [names[i] for i in sorted(possible)]
    # Strictly unique: two reliable assessors both give B 1 and all others 0.
    U=np.array([[[0],[1],[0]],[[0],[1],[0]]],float)
    cu=criteria(U,1,tau,cost,True)
    assert not potential_competitors(cu,w,1)
    # Strict reversal is included in the non-strict candidates.
    cr=criteria(A,1,tau,cost,False)
    assert set(overtakers(cr,w,0)) <= potential_competitors(cr,w,0)
    rng=np.random.default_rng(20261230)
    scan_cases=0
    for h in (2,3,4,7,12,32,128,512):
        for _ in range(250):
            a=rng.integers(-20,21,size=(h,2))
            l,u=a.min(1),a.max(1); b=int(rng.integers(h))
            assert scan_width(l,u,b)==old_width(l,u,b)
            scan_cases+=1
    # Additional checks for the actual university panel, all 92 subsets.
    Y,W,T,C=university(str(Path(__file__).resolve().parents[1]/'orp_v4'/'University_case'/'ORP_university_synthetic_ratings.csv'))
    normalized=scale(Y,T,C)
    rows=[]
    for b in (1,2,3):
        row={'b':b,'sets':0,'no_strict_fixed':0,'no_strict_all':0,'unique_fixed':0,'unique_all':0}
        for bad in combinations(range(len(Y)),b):
            fixed=np.delete(Y,bad,0); row['sets']+=1
            for everyone,key in ((False,'fixed'),(True,'all')):
                F=(normalized if everyone else np.delete(normalized,bad,0)).mean(0)
                x=choose(F,W); cs=criteria(fixed,b,T,C,everyone)
                strict=set(overtakers(cs,W,x)); possible=potential_competitors(cs,W,x)
                assert strict <= possible
                row['no_strict_'+key]+=not strict
                row['unique_'+key]+=not possible
        rows.append(row)
    result={'tie_example':{'baseline_choice':'B','after_tie_break':'A','strict_overtakers':[],
        'potential_competitors':['A'],'certificate':'not unique'},
        'unique_primary_control':'passed','strict_subset_check':'passed','scan_equivalence_cases':scan_cases,'university':rows}
    return result

if __name__=='__main__':
    result=check()
    print(json.dumps(result,indent=2))
    Path('tie_boundary_checks.json').write_text(json.dumps(result,indent=2)+'\n')
