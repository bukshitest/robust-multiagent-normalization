from synthetic import C,F,M,gen,norm,ep,adapt,winner,P
import numpy as np,pandas as pd
from itertools import product
names=['Median–IQR','Median–MAD','Trimmed min–max','Regularized pooled quantiles']
grids=[(.5,1,1.5,2,3,4),(.5,1,1.5,2,3,4),(1,2,3,5),F]
def newnorm(x,m,t):
 if m==2:
  s=np.sort(x,axis=1);l=s[:,int(t)].min(0);u=s[:,-1-int(t)].max(0)
 elif m==3:l,u=ep(x,3)
 else:
  a=x.reshape(-1,3);med=np.median(a,0);s=np.ptp(np.quantile(a,[.25,.75],axis=0),axis=0) if m==0 else np.median(np.abs(a-med),0);l=med-t*s;u=med+t*s
 d=u-l;den=np.maximum(d,t if m==3 else 0);y=np.clip((x-l)/np.where(den>0,den,1),0,1);y[:,:,den==0]=1;return y

def collapse():
 rng=np.random.default_rng(2026121517);rows=[]
 for scale,ratio,t in product([2.**-7,2.**-3,1.],[-.125,0,2.**-12,2.**-8,2.**-4],range(40)):
  w=scale*ratio;z=scale-w/2;L=np.array([0,scale-w]);U=L+scale
  a=L[:,None]+scale*rng.uniform(0,1,(2,35));a[:,0]=L;a[:,1]=U
  x=np.concatenate([a,np.full((1,35),z)])
  # Shift source 2 leftward, opening overlap from a touching configuration.
  eps=scale*2.**-14;xp=x.copy();xp[1]-=eps
  ref=(a[0]-L.min())/(U.max()-L.min())
  for f in [0]+F:
   def transform(v):
    lo=np.median(v.min(1));hi=np.median(v.max(1));d=hi-lo;den=max(d,f);return (np.clip((v[0]-lo)/den,0,1) if den else np.ones(35)),d
   y,d=transform(x);yp,dp=transform(xp);e=np.abs(y-yp);bound=min(1,eps/f) if f else 1
   assert e.max()<=bound+1e-12
   rows.append(dict(scale=scale,ratio=ratio,trial=t,floor=f,width=d,perturbed_width=dp,mae=np.abs(y-ref).mean(),drift=e.mean(),max_drift=e.max(),bound=bound,contrast=np.ptp(y)))
 df=pd.DataFrame(rows);df.to_csv(P/'v16_collapse.csv',index=False);print('COLLAPSE',df[df.floor.isin([0,.02])].groupby(['ratio','floor'])[['mae','drift','max_drift','contrast']].mean().to_string(),flush=True)

def main():
 rng=np.random.default_rng(2026121504);rows=[]
 for ci,c in enumerate(C):
  for trial in range(6):
   z,a,b,g=gen(rng,*c)
   for m,grid in enumerate(grids):
    for t in grid:
     loss=.5*(np.abs(newnorm(a,m,t)-z).mean()+np.abs(newnorm(b,m,t)[g]-z).mean());rows.append((ci,trial,names[m],t,loss))
 cal=pd.DataFrame(rows,columns=['cell','trial','method','parameter','loss']);cal.to_csv(P/'v16_calibration.csv',index=False);ls=cal.groupby(['method','parameter']).loss.mean();best={n:float(ls[n].idxmin()) for n in names};print('calibration',best,ls,flush=True)
 rng=np.random.default_rng(2026121505);rows=[];sensitivity=[];verify=[]
 for ci,c in enumerate(C):
  k,r,s,h,p=c;profiles=[gen(rng,*c) for _ in range(20)]
  for m,n in enumerate(names):
   ys=np.array([newnorm(b,m,best[n]) for z,a,b,g in profiles]);ad,its,ok=adapt(ys)
   for t,((z,a,b,g),y) in enumerate(zip(profiles,ys)):
    ref,u=winner(z);mae=np.abs(y[g]-z).mean()
    for agg,v in [('Mean',y.mean(0)),('Adaptive',ad[t])]:
     w,_=winner(v);rows.append(dict(cell=ci,trial=t,regime=r,method=n,aggregation=agg,mae=mae,retained=int(w==ref),regret=u[ref]-u[w],iterations=int(its[t]) if agg=='Adaptive' else 0,converged=bool(ok[t]) if agg=='Adaptive' else True))
  for t,(z,a,b,g) in enumerate(profiles):
   ref,u=winner(z)
   for f in F:
    y,d=norm(b,2,f);w,_=winner(y.mean(0));sensitivity.append(dict(cell=ci,trial=t,regime=r,floor=f,mae=np.abs(y[g]-z).mean(),retained=int(w==ref),regret=u[ref]-u[w],activation=np.mean(d<f)))
   y,_=norm(b,2,.02);w,_=winner(y.mean(0));verify.append((ci,t,np.abs(y[g]-z).mean(),int(w==ref),u[ref]-u[w]))
  if ci%48==0:print('cell',ci,flush=True)
 df=pd.DataFrame(rows);df.to_csv(P/'v16_test.csv',index=False);sen=pd.DataFrame(sensitivity);sen.to_csv(P/'v16_sensitivity.csv',index=False)
 old=pd.read_csv(P/'synthetic_test.csv');base=old[(old.method==M[2])&(old.aggregation=='Mean')].sort_values(['cell','trial']);v=np.array(verify);assert np.max(np.abs(v[:,2:]-base[['mae','retained','regret']].to_numpy()))<1e-12
 a=pd.concat([old,df],ignore_index=True);a=a[(a.aggregation=='Adaptive')&(a.regime==1)];metrics=['mae','regret','retained'];b=a[a.method==M[2]].set_index(['cell','trial']).sort_index();rng=np.random.default_rng(2026121516);bs=[]
 for n in [M[3]]+names:
  d=(b[metrics]-a[a.method==n].set_index(['cell','trial']).sort_index()[metrics]).to_numpy().reshape(-1,20,3);N=len(d);idx=rng.integers(20,size=(2000,N,20));m=d[np.arange(N)[None,:,None],idx].mean((1,2));q=np.quantile(m,[.025,.975],axis=0)
  for j,key in enumerate(metrics):bs.append(dict(method=n,metric=key,mean=d.mean((0,1))[j],lo=q[0,j],hi=q[1,j]))
 pd.DataFrame(bs).to_csv(P/'v16_bootstrap.csv',index=False)
 print('NEW',df.groupby(['regime','aggregation','method'])[['mae','retained','regret','converged']].mean().to_string(),flush=True);print('SENS',sen.groupby(['regime','floor'])[['mae','retained','regret','activation']].mean().to_string(),flush=True);print('BOOT',pd.DataFrame(bs).to_string(index=False),flush=True)
if __name__=='__main__':
 collapse();main()
