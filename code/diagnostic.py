"""Section 6.13: Theorem 1 diagnostic with unknown replacement roster on the eight-assessor television panel."""
import numpy as np,itertools,csv
from panels import data
X=data()['Televisions'][0];K=8;l=X.min(1);u=X.max(1);rows=[]
def rng_med(L,U,z,b):return np.median(np.r_[U,[z]*b])-np.median(np.r_[L,[z]*b])
for j in range(X.shape[2]):
    for b in (1,2,3):
        ex=[];mg=[]
        for s in itertools.combinations(range(K),K-b):
            L,U=np.sort(l[list(s),j]),np.sort(u[list(s),j]);ex.append(min(rng_med(L,U,z,b) for z in np.r_[L,U]))
            k1,k2=4,5;mg.append(max(0,(U[k1-b-1]+U[k2-b-1])/2-(L[k1-1]+L[k2-1])/2))
        rows.append(dict(attribute=j,b=b,observed=np.median(u[:,j])-np.median(l[:,j]),exact=min(ex),marginal=min(mg)))
        assert min(ex)>=min(mg)-1e-12
with open('diagnostic.csv','w',newline='') as f:w=csv.DictWriter(f,rows[0]);w.writeheader();w.writerows(rows)
for b in (1,2,3):
    r=[q for q in rows if q['b']==b];print(b,'min exact',min(q['exact'] for q in r),'min marg',min(q['marginal'] for q in r),'marg zero',sum(q['marginal']<=1e-12 for q in r),'strict',sum(q['exact']>q['marginal']+1e-9 for q in r),'floor .242 active possible',sum(q['exact']<.242 for q in r))
