"""Recompute fixed-mean synthetic experiments from the archived source."""
import sys, pathlib, json, numpy as np, pandas as pd
repo=pathlib.Path(sys.argv[1]).resolve(); out=pathlib.Path(sys.argv[2]).resolve();out.mkdir(parents=True,exist_ok=True)
sys.path.insert(0,str(repo/'code'))
from synthetic import C,F,M,gen,norm,winner
from experiment_v16 import names,grids,newnorm
rng=np.random.default_rng(2026121504); cal=[]; cal2=[]
for ci,c in enumerate(C):
 for t in range(6):
  z,a,b,g=gen(rng,*c)
  for f in F:cal.append((ci,t,f,.5*(np.abs(norm(a,2,f)[0]-z).mean()+np.abs(norm(b,2,f)[0][g]-z).mean())))
  for m,grid in enumerate(grids):
   for p in grid:cal2.append((ci,t,names[m],p,.5*(np.abs(newnorm(a,m,p)-z).mean()+np.abs(newnorm(b,m,p)[g]-z).mean())))
c1=pd.DataFrame(cal,columns=['cell','trial','floor','loss']); c2=pd.DataFrame(cal2,columns=['cell','trial','method','parameter','loss'])
f=float(c1.groupby('floor').loss.mean().idxmin()); best={n:float(c2[c2.method==n].groupby('parameter').loss.mean().idxmin()) for n in names}
print('calibration',f,best,flush=True)
rng=np.random.default_rng(2026121505);rows=[];sen=[]
for ci,c in enumerate(C):
 k,r,*_=c
 for t in range(20):
  z,a,b,g=gen(rng,*c);ref,u=winner(z)
  for m,n in enumerate(M+names):
   y=norm(b,m,f)[0] if m<5 else newnorm(b,m-5,best[n]); w,_=winner(y.mean(0))
   rows.append((ci,t,r,n,np.abs(y[g]-z).mean(),int(w==ref),u[ref]-u[w]))
  for ff in F:
   y,d=norm(b,2,ff);w,_=winner(y.mean(0));sen.append((ci,t,r,ff,np.abs(y[g]-z).mean(),int(w==ref),u[ref]-u[w],np.mean(d<ff)))
df=pd.DataFrame(rows,columns=['cell','trial','regime','method','mae','retained','regret']); sens=pd.DataFrame(sen,columns=['cell','trial','regime','floor','mae','retained','regret','activation'])
def compare(new,old,key,metric):
 a=new.set_index(key).sort_index();b=old.set_index(key).sort_index();assert a.index.equals(b.index)
 d=(a[metric]-b[metric]).abs().max().to_dict();assert max(d.values())<1e-10,d;return {'rows':len(a),'max_abs_difference':d}
a=repo/'archive'; old=pd.concat([pd.read_csv(a/'synthetic_test.csv'),pd.read_csv(a/'v16_test.csv')]);old=old[old.aggregation=='Mean']
result={'calibration':compare(c1,pd.read_csv(a/'synthetic_calibration.csv'),['cell','trial','floor'],['loss']), 'comparator_calibration':compare(c2,pd.read_csv(a/'v16_calibration.csv'),['cell','trial','method','parameter'],['loss']), 'chosen_floor':f,'chosen_comparators':best,'test':compare(df,old,['cell','trial','method'],['mae','retained','regret']),'sensitivity':compare(sens,pd.read_csv(a/'v16_sensitivity.csv'),['cell','trial','floor'],['mae','retained','regret','activation'])}
sub=df[df.regime==1];m=sub[sub.method==M[2]].set_index(['cell','trial']).sort_index();n=sub[sub.method==names[2]].set_index(['cell','trial']).sort_index();d=(m[['mae','retained','regret']]-n[['mae','retained','regret']]).to_numpy().reshape(-1,20,3)
rng=np.random.default_rng(2026121516);idx=rng.integers(20,size=(2000,len(d),20));q=d[np.arange(len(d))[None,:,None],idx].mean((1,2));result['paired_bootstrap']={'seed':2026121516,'replicates':2000,'metric_order':['mae','retained','regret'],'difference':d.mean((0,1)).tolist(),'ci95':np.quantile(q,[.025,.975],axis=0).tolist()}
(out/'synthetic_verification.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2),flush=True)
df.groupby(['regime','method'])[['mae','retained','regret']].mean().to_csv(out/'synthetic_mean_summary.csv');sens.groupby(['regime','floor'])[['mae','retained','regret','activation']].mean().to_csv(out/'floor_summary.csv')
