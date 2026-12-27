"""Section 6.11 (extension): oracle-free selection. After T0 endpoint iterations every normal agent normalizes
its own matrix; W-MSR is then run on every score entry and each normal agent selects from its own state."""
import numpy as np,csv
from resilient_scale import circulant,is_rs_robust,run_consensus,choose,W,F,K,N,OFFSETS
SEED,DRAWS,T0,TS,TAU=2026122404,400,20,[0,2,5,10,15,20,30,40],.02
A=circulant(K,OFFSETS);NB=np.array([np.flatnonzero(A[i]) for i in range(K)])
def step(X,normal,adv):
    """X: K x m states; adv: malicious broadcast (m,). Vectorized W-MSR (uniform weights)."""
    s=X.copy();s[~normal]=adv;nb=np.sort(s[NB],1);x=X[:,None]            # K,8,m
    up=(nb>x).sum(1)[:,None];lo=(nb<x).sum(1)[:,None];r=np.arange(8)[None,:,None]
    keep=(r>=np.minimum(F,lo))&(r<8-np.minimum(F,up));new=(X+(nb*keep).sum(1))/(1+keep.sum(1));new[~normal]=X[~normal];return new
def main(adv=lambda x,sg:np.where(sg,x.max(0),x.min(0)),out='end_to_end.csv'):
    assert is_rs_robust(A,F+1,F+1);rng=np.random.default_rng(SEED);rows=[]
    for lab,om in [('2^-8',2.**-8),('2^-4',2.**-4),('2^-1',.5)]:
        st={t:[0]*5 for t in TS};hull=0
        for _ in range(DRAWS):
            normal=np.ones(K,bool);normal[rng.choice(K,F,replace=False)]=False;idx=np.flatnonzero(normal);lat=rng.beta(2,2,(N,3));Y=np.zeros((K,N,3))
            for i in idx:
                y=lat+rng.normal(0,.004,(N,3))+rng.uniform(-.04,.04,3);c=rng.uniform(0,1,N);c[:2]=[0,1];rng.shuffle(c);y[:,0]=rng.uniform()+om*c;Y[i]=y
            S=np.zeros((K,N,3))
            for j in range(3):
                l=np.where(normal,Y[:,:,j].min(1),0);u=np.where(normal,Y[:,:,j].max(1),0);a,b=run_consensus(l,u,A,normal,T0)
                for i in idx:S[i,:,j]=np.clip((Y[i,:,j]-a[-1,i])/max(b[-1,i]-a[-1,i],TAU),0,1)
            orc,_=choose(S[idx].mean(0));X=S.reshape(K,-1);lo0,hi0=X[idx].min(0),X[idx].max(0);sg=rng.random(N*3)<.5
            for t in range(max(TS)+1):
                if t in st:
                    hull+=int((X[idx]<lo0-1e-12).any() or (X[idx]>hi0+1e-12).any())
                    ch=[choose(X[i].reshape(N,3)) for i in idx];c0=[c for c,_ in ch];dj=np.ptp(X[idx],0).reshape(N,3).max(0);E=(W*dj).max();cert=max(m for _,m in ch)>4*E
                    q=st[t];same=len(set(c0))==1;q[0]+=same;q[1]+=cert;q[2]+=cert and not same;q[3]+=same and c0[0]==orc;q[4]=max(q[4],dj.max())
                X=step(X,normal,adv(X[idx],sg))
        assert hull==0
        for t in TS:rows.append(dict(omega=lab,t=t,unanimous=st[t][0],certified=st[t][1],certified_disagree=st[t][2],unanimous_and_oracle=st[t][3],max_spread=st[t][4],total=DRAWS))
    assert all(r['certified_disagree']==0 for r in rows)
    with open(out,'w',newline='') as f:w=csv.DictWriter(f,rows[0]);w.writeheader();w.writerows(rows)
    for r in rows:print(r)
if __name__=='__main__':
    # cross-check the vectorized step against the archived scalar implementation
    from resilient_scale import wmsr_step
    g=np.random.default_rng(1)
    for _ in range(300):
        n=np.ones(K,bool);n[g.choice(K,2,replace=False)]=False;x=np.round(g.random((K,4)),1);v=g.random(4)
        a=step(x,n,v);b=np.column_stack([wmsr_step(x[:,k],A,n,v[k]) for k in range(4)]);assert np.allclose(a,b)
    main()
    main(lambda x,sg:x.mean(0),'end_to_end_control.csv')   # control: no manipulation in the score stage
