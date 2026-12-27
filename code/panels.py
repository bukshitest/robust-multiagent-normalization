"""Section 6.12: natural rating panels, straight-lining and unit errors. All settings frozen from Sections 6.2 and 6.6."""
import numpy as np,pandas as pd
import pyreadr
from panel_loader import _cube,D
W=np.array([.40,.35,.25]);SEED=2026122401;DR=2000
NAMES=['Global min-max','Median extrema','Regularized median','Pooled quantiles','Median local quantiles','Median-IQR','Median-MAD','Trimmed min-max','Regularized pooled quantiles']
def scales(x,S):
    """x: K,n,3 -> dict method->(lower,denominator)"""
    a=x.reshape(-1,3);l=np.median(x.min(1),0);u=np.median(x.max(1),0);o={}
    o[0]=(a.min(0),np.ptp(a,0));o[1]=(l,u-l);o[2]=(l,np.maximum(u-l,.02*S))
    q=np.quantile(a,[.1,.25,.5,.75,.9],axis=0);o[3]=(q[0],q[4]-q[0]);o[8]=(q[0],np.maximum(q[4]-q[0],.01*S))
    z=np.median(np.quantile(x,[.1,.9],axis=1),axis=1);o[4]=(z[0],z[1]-z[0])
    s=1.5*(q[3]-q[1]);o[5]=(q[2]-s,2*s);s=3*np.median(np.abs(a-q[2]),0);o[6]=(q[2]-s,2*s)
    t=np.sort(x,1);l=t[:,1].min(0);o[7]=(l,t[:,-2].max(0)-l);return o
def nz(x,sc):
    l,d=sc;y=np.clip((x-l)/np.where(d>0,d,1),0,1);y[...,d<=0]=1;return y
def win(F):
    s=np.round((W*(F.max(0)-F)).max(1),12);return int(np.lexsort((np.arange(len(F)),-np.round((W*F).sum(1),12),s))[0])
def data():
    o={}
    T=pyreadr.read_r(D+'/lmerTest/data/TVbo.rda')['TVbo'];cr=list(T.columns[4:]);T['prod']=T.TVset.astype(str)+'_'+T.Picture.astype(str)
    o['Televisions']=(_cube(T[T.Repeat.astype(str)=='0'],'Assessor','prod',cr),1.4,13.5,(3,5))
    T=pyreadr.read_r(D+'/SensoMineR/data/chocolates.rda')['sensochoc'];o['Chocolates']=(_cube(T[T.Session.astype(str)=='1'],'Panelist','Product',list(T.columns[4:])),0,10,(3,5,7))
    for k,f,a,p,hi in [('Creams','cream_id','juge','produit',10),('Perfumes','perfume_ideal','user','product',100)]:
        T=pyreadr.read_r(D+'/SensoMineR/data/%s.rda'%f)[f];cr=[c for c in T.columns[2:] if not c.startswith('id_') and c!='liking'];o[k]=(_cube(T,a,p,cr),0,hi,(3,5,7))
    return o
def main():
    rng=np.random.default_rng(SEED);rows=[]
    for ds,(X,lo,hi,Ks) in data().items():
        A,n,J=X.shape;S=hi-lo;print(ds,X.shape,flush=True)
        for K in Ks:
            for t in range(DR):
                p=rng.permutation(A);src=p[:K];ref=p[K:];cj=rng.choice(J,3,replace=False)
                x=X[src][:,:,cj];z=X[ref][:,:,cj].mean(0);z=(z-z.min(0))/np.ptp(z,0)
                U=-(W*(1-z)).max(1);wr=win(z);b=(K-1)//2;bad=rng.choice(K,b,replace=False);good=np.setdiff1d(np.arange(K),bad)
                sl=x.copy();sl[bad]=rng.uniform(lo,hi,(b,1,3));ue=x.copy();ue[bad,:,rng.integers(3)]*=10
                pi=rng.choice(good);sg=rng.choice([-1,1])
                for cond,v in [('clean',x),('straight-lining',sl),('unit error',ue)]:
                    sc=scales(v,S);pts=[]
                    for e in (2.**-14,.005):
                        w=v.copy();w[pi]+=sg*e*S;pts.append((w,scales(w,S)))
                    for m in range(9):
                        y=nz(v,sc[m]);c=win(y.mean(0));d=sc[m][1]
                        rows.append((ds,K,t,cond,NAMES[m],np.abs(y[good]-z).mean(),c==wr,U[wr]-U[c],*(win(nz(w,q[m]).mean(0))!=c for w,q in pts),(d<=0).any(), m==2 and bool((d<=.02*S*(1+1e-12)).any())))
    df=pd.DataFrame(rows,columns='dataset K trial condition method mae retained regret change_tiny change_small zero active'.split());df.to_csv('panels.csv.gz',index=False)
    df.groupby(['dataset','condition','method'],sort=False)[['mae','retained','regret','change_tiny','change_small','zero','active']].mean().reset_index().to_csv('panels_summary.csv',index=False)
    df[df.method=='Median extrema'].groupby(['dataset','condition','K'],sort=False).zero.sum().reset_index().to_csv('panels_zero_range.csv',index=False)
    pd.set_option('display.width',200)
    for c in ('clean','straight-lining','unit error'):
        print(c);print(df[df.condition==c].groupby(['dataset','method'],sort=False)[['mae','retained','regret','change_tiny','change_small','zero','active']].mean().round(4).to_string())
if __name__=='__main__':main()
