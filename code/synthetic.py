import numpy as np,pandas as pd
from itertools import product
from pathlib import Path
from reproduce import winner
P=Path(__file__).parent
M=['Global min–max','Median extrema','Regularized median','Pooled quantiles','Median local quantiles']; F=[.002,.005,.01,.02,.04,.08,.16]; C=list(product([3,4,7,12],range(3),['wide','narrow'],['low','high'],['spike','shift','collapse']))
def gen(rng,k,r,s,h,p):
 z=rng.beta(2,2,(35,3));z=(z-z.min(0))/np.ptp(z,axis=0);span=np.array([.015 if s=='narrow' else .5,.5,1]);o=rng.uniform(-.5,.5,3);h=.04 if h=='low' else .65;a=o+z*span+rng.uniform(-h,h,(k,1,3))*span+rng.normal(0,.004,(k,35,3));b=a.copy();n=[0,(k-1)//2,(k+1)//2][r];idx=rng.choice(k,n,replace=False) if n else np.array([],int);g=np.ones(k,bool);g[idx]=False
 if n:
  if p=='spike':
   for i in idx:
    for j in range(3):b[i,rng.integers(35),j]+=rng.choice([-1,1])*5*span[j]
  elif p=='shift':b[idx]+=rng.choice([-1,1],3)*2*span
  else:b[idx]=o+rng.uniform(.25,.75,3)*span
 return z,a,b,g
def ep(x,m):
 if m==0:return x.min((0,1)),x.max((0,1))
 if m in (1,2):return np.median(x.min(1),0),np.median(x.max(1),0)
 if m==3:return np.quantile(x.reshape(-1,3),[.1,.9],axis=0)
 return np.median(np.quantile(x,[.1,.9],axis=1),axis=1)
def norm(x,m,f):
 l,u=ep(x,m);d=u-l;den=np.maximum(d,f if m==2 else 0);y=np.clip((x-l)/np.where(den>0,den,1),0,1);y[:,:,den==0]=1;return y,d
from scipy.spatial.distance import cdist
def dist(y):
 b,k,n,j=y.shape; return np.array([cdist(a,a,metric="cityblock")/(n*j) for a in y.reshape(b,k,n*j)])
def step(w,y):
 k=y.shape[1];mask=~np.eye(k,dtype=bool);f=min(.05,.5/(k-1));u=w*np.exp(-50*dist(y));u/=u.sum(-1,keepdims=True);return (1-(k-1)*f)*u+f*mask
def adapt(y):
 y=y.copy();b,k=y.shape[:2];w=np.broadcast_to((~np.eye(k,dtype=bool))/(k-1),(b,k,k)).copy();its=np.zeros(b,int)
 for i in range(1,101):
  q=np.flatnonzero(its==0)
  if not len(q):break
  a=y[q];w[q]=step(w[q],a);y[q]=.7*a+.3*np.einsum('bij,bjrc->birc',w[q],a);its[q[np.ptp(y[q],axis=1).max((1,2))<=.01]]=i
 ok=its>0;its[~ok]=100;return y.mean(1),its,ok
def main():
 rng=np.random.default_rng(2026121504);rows=[]
 for ci,c in enumerate(C):
  for t in range(6):
   z,a,b,g=gen(rng,*c)
   for f in F:rows.append((ci,t,f,.5*(np.abs(norm(a,2,f)[0]-z).mean()+np.abs(norm(b,2,f)[0][g]-z).mean())))
 cal=pd.DataFrame(rows,columns=['cell','trial','floor','loss']);cal.to_csv(P/'synthetic_calibration.csv',index=False);loss=cal.groupby('floor').loss.mean();f=float(loss.idxmin());print(loss,flush=True)
 rng=np.random.default_rng(2026121505);rows=[]
 for ci,c in enumerate(C):
  k,r,s,h,p=c;profiles=[gen(rng,*c) for t in range(20)]
  for m,name in enumerate(M):
   aa=[];bb=[];ds=[]
   for z,a,b,g in profiles:
    y,_=norm(a,m,f);x,d=norm(b,m,f);aa.append(y);bb.append(x);yg=y[g];xg=x[g];pair=np.triu_indices(g.sum(),1);dd=np.abs(np.abs(yg[:,None]-yg[None,:]).mean((-2,-1))-np.abs(xg[:,None]-xg[None,:]).mean((-2,-1)));ds.append(dict(mae=np.abs(xg-z).mean(),drift=np.abs(xg-yg).mean(),pair_drift=dd[pair].mean() if len(pair[0]) else np.nan,boundary=((xg==0)|(xg==1)).mean(),zero=bool(np.any(d==0)),activation=np.mean(d<f) if m==2 else 0))
   aa=np.array(aa);bb=np.array(bb);w=(~np.eye(k,dtype=bool))/(k-1);tv=.5*np.abs(step(w,aa)-step(w,bb)).sum(-1).mean(-1);ad,it,ok=adapt(bb)
   for t,((z,a,b,g),diag) in enumerate(zip(profiles,ds)):
    ref,u=winner(z)
    for agg,y in [('Mean',bb[t].mean(0)),('Adaptive',ad[t])]:
     choice,_=winner(y);rows.append(dict(cell=ci,trial=t,K=k,regime=r,span=s,heter=h,pattern=p,method=name,aggregation=agg,**diag,trust_tv=tv[t],retained=int(choice==ref),regret=u[ref]-u[choice],iterations=it[t] if agg=='Adaptive' else 0,converged=bool(ok[t]) if agg=='Adaptive' else True))
  if ci%24==0:print('cell',ci,flush=True)
 df=pd.DataFrame(rows);assert len(df)==28800;df.to_csv(P/'synthetic_test.csv',index=False);a=df[df.aggregation=='Adaptive'];rng=np.random.default_rng(2026121506);rows=[];metrics=['mae','regret','retained']
 for label,reg in [('Reliable majority',1),('All profiles',None)]:
  ss=a if reg is None else a[a.regime==reg];base=ss[ss.method==M[2]].set_index(['cell','trial']).sort_index()
  for m in [0,1,4]:
   other=ss[ss.method==M[m]].set_index(['cell','trial']).sort_index();d=(base[metrics]-other[metrics]).to_numpy().reshape(-1,20,3);n=len(d);idx=rng.integers(20,size=(2000,n,20));means=d[np.arange(n)[None,:,None],idx].mean((1,2));q=np.quantile(means,[.025,.975],axis=0);point=d.mean((0,1))
   for i,key in enumerate(metrics):rows.append(dict(subset=label,method=M[m],metric=key,mean=point[i],lo=q[0,i],hi=q[1,i]))
 pd.DataFrame(rows).to_csv(P/'synthetic_bootstrap.csv',index=False);print(a.groupby(['regime','method'])[['mae','retained','regret','activation','iterations','converged']].mean().to_string(),flush=True)
if __name__=='__main__':main()
