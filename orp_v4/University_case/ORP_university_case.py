"""Reproduce the illustrative synthetic university digital-platform decision.
No measurements from a real university or panel are used."""
from pathlib import Path
import csv, json, itertools
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT=Path(__file__).resolve().parent
SEED=20261228
rng=np.random.default_rng(SEED)
K,n,J=8,12,3
weights=np.array([.40,.35,.25])
directions=np.array([1,1,-1])
labels=["Functional coverage","Integration readiness","Implementation burden"]
# Hypothetical score scale [0,10], 0.1 increments. All design parameters fixed.
reference=rng.uniform(1.8,8.2,(n,J))
offset=rng.normal(0,.5,(K,1,J))
noise=rng.normal(0,.35,(K,n,J))
Y=np.round(np.clip(reference[None,:,:]+offset+noise,0,10),1)
tau=2.0
def bounds(A, rule):
    if rule=="median":
        return np.median(A.min(axis=1),axis=0),np.median(A.max(axis=1),axis=0)
    if rule=="trimmed":
        z=np.sort(A,axis=1)
        return z[:,1,:].min(axis=0),z[:,-2,:].max(axis=0)
    if rule=="minmax": return A.min(axis=(0,1)),A.max(axis=(0,1))
    raise ValueError(rule)
def norm(A,L,H,floor):
    D=np.maximum(H-L,floor)
    v=np.divide(A-L,D,out=np.ones_like(A,dtype=float),where=D>0)
    v=np.clip(v,0,1)
    return np.where(directions==1,v,1-v)
def select(A,rule,ids=None,scale=None):
    L,H=bounds(A,rule) if scale is None else scale
    vals=norm(A,L,H,tau if rule=="median" else 0)
    F=vals[ids].mean(axis=0) if ids is not None else vals.mean(axis=0)
    S=((F.max(axis=0)-F)*weights).max(axis=1)
    order=np.lexsort((np.arange(n),-(F@weights),S))
    return int(order[0]),F,S,order
def minimum_width_scan(lower,upper,b):
    """Theorem 1 / Algorithm 1; O(h log h), with exact 0.1-point input."""
    l=np.rint(10*lower).astype(int); u=np.rint(10*upper).astype(int)
    from collections import Counter
    cl,cu=Counter(l),Counter(u)
    z=sorted(cl.keys()|cu.keys()); k=len(l)+b
    g=lambda t: int(t>=(k+1)//2)+int(t>=k//2+1)
    A=B=total=0
    for x,y in zip(z,z[1:]):
        A+=cl[x]; B+=cu[x]
        total+=(y-x)*min(g(A)-g(B),g(A+b)-g(B+b))
    return total/20

def endpoint_limits(A,b):
    l=np.sort(A.min(axis=1),axis=0)
    u=np.sort(A.max(axis=1),axis=0)
    k1,k2=(K+1)//2-1,(K+2)//2-1
    Llo=(l[k1-b]+l[k2-b])/2
    Lhi=(l[k1]+l[k2])/2
    Hlo=(u[k1-b]+u[k2-b])/2
    Hhi=(u[k1]+u[k2])/2
    dmin=np.empty(J)
    for j in range(J):
        points=np.unique(np.r_[l[:,j],u[:,j]])
        dmin[j]=minimum_width_scan(l[:,j],u[:,j],b)
        brute=min(np.median(np.r_[u[:,j],np.repeat(z,b)])-np.median(np.r_[l[:,j],np.repeat(z,b)]) for z in points)
        assert abs(dmin[j]-brute)<1e-12
    return Llo,Lhi,Hlo,Hhi,dmin,Hhi-Llo
winner,F,S,order=select(Y,"median")
L,H=bounds(Y,"median")
results=dict(seed=SEED,weights=weights.tolist(),rating_increment=.1,tau=tau,baseline={"winner":int(winner+1),"scores":F.tolist(),"shortfall":S.tolist(),"order":(order+1).tolist(),"margin":float(S[order[1]]-S[order[0]]),"lower":L.tolist(),"upper":H.tolist(),"winners":{r:select(Y,r)[0]+1 for r in ["median","trimmed","minmax"]}},bounds=[],error=[])
for b in range(4):
    lows=[]; highs=[]; gaps=[]; cert=0; rules=["median","trimmed","minmax"]; changes={r:[0,0] for r in rules}
    for bad in itertools.combinations(range(K),b):
        idx=np.array([i for i in range(K) if i not in bad])
        A=Y[idx]; Llo,Lhi,Hlo,Hhi,dmin,dmax=endpoint_limits(A,b)
        gap=np.abs(norm(A,Llo,Hlo,tau)-norm(A,Lhi,Hhi,tau)).max(axis=(0,1))
        lows.append(dmin); highs.append(dmax); gaps.append(gap)
        w,_,ss,oo=select(Y,"median",idx)
        margin=ss[oo[1]]-ss[oo[0]]
        cert+=int(margin>4*max(weights*gap)+1e-12)
        if b:
            for j in range(J):
                B=Y.copy(); B[list(bad),:,j]*=10
                for r in rules:
                    changes[r][0]+=int(select(B,r)[0]!=select(Y,r)[0])
                    changes[r][1]+=int(select(B,r,idx)[0]!=select(Y,r,idx)[0])
    results["bounds"].append({"b":b,"sets":len(lows),"min_width":np.min(lows,axis=0).tolist(),"max_width":np.max(highs,axis=0).tolist(),"max_gap":np.max(gaps,axis=0).tolist(),"certified_sets":cert})
    if b: results["error"].append({"b":b,"cases":len(lows)*J,"changes":changes})
with open(OUT/"ORP_university_synthetic_ratings.csv","w",newline="") as f:
    w=csv.writer(f); w.writerow(["assessor","alternative",*labels])
    for i in range(K):
        for a in range(n): w.writerow([i+1,f"P{a+1:02d}",*Y[i,a]])
(OUT/"ORP_university_case_results.json").write_text(json.dumps(results,indent=2))
fig,axs=plt.subplots(1,3,figsize=(10,3.8),sharey=True)
for j,ax in enumerate(axs):
    ax.axvspan(L[j],H[j],color="#d9e6ee")
    for i in range(K):
        a,c=Y[i,:,j].min(),Y[i,:,j].max()
        ax.plot([a,c],[i+1,i+1],color="#344d5d",lw=2,marker="o",ms=4)
    # Show the exact worst-case width on its own baseline (position not an endpoint).
    d=results["bounds"][3]["min_width"][j]
    ax.plot([0,d],[0,0],color="#17232c",lw=4,solid_capstyle="butt")
    ax.set_title(labels[j],fontsize=10)
    ax.set_xlim(-.2,10.2);ax.set_xticks([0,2,4,6,8,10]);ax.set_yticks(range(9),["min. width"]+[str(i) for i in range(1,9)])
    ax.set_xlabel("Synthetic rating (0–10)");ax.grid(axis="x",alpha=.2)
axs[0].set_ylabel("Synthetic assessor")
fig.tight_layout(); fig.savefig(OUT/"ORP_university_case_figure.png",dpi=600,bbox_inches="tight"); fig.savefig(OUT/"ORP_university_case_figure.pdf",bbox_inches="tight")
print(json.dumps(results,indent=2))
