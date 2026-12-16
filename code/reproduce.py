import numpy as np, pandas as pd, json
from pathlib import Path
from sklearn.datasets import load_wine
from itertools import product
from copy import deepcopy
P=Path(__file__).parent

def scale(x, floor):
    l=np.median(x.min(axis=1),axis=0); u=np.median(x.max(axis=1),axis=0)
    return l,np.maximum(u-l,floor)

def local_reports(x,cycle='cycle-001',schema='schema-001'):
    return [dict(source=i,cycle=cycle,schema=schema,lower=a.min(0).tolist(),upper=a.max(0).tolist()) for i,a in enumerate(x)]

def coordinator(reports,k,j,floor,cycle='cycle-001',schema='schema-001'):
    floor=np.asarray(floor,float)
    if floor.shape!=(j,) or not np.isfinite(floor).all() or np.any(floor<=0): raise ValueError('floor')
    if len(reports)!=k or {r['source'] for r in reports}!=set(range(k)): raise ValueError('roster')
    lo=[];hi=[]
    for r in reports:
        if r['cycle']!=cycle or r['schema']!=schema: raise ValueError('version')
        a,b=np.asarray(r['lower'],float),np.asarray(r['upper'],float)
        if a.shape!=(j,) or b.shape!=(j,) or not np.isfinite(a).all() or not np.isfinite(b).all() or np.any(a>b): raise ValueError('endpoints')
        lo.append(a);hi.append(b)
    l=np.median(lo,axis=0);u=np.median(hi,axis=0)
    return l,np.maximum(u-l,floor)

def normalize(x,l,d,cost):
    y=np.clip((x-l)/d,0,1); y[...,cost]=1-y[...,cost]; return y

def direct(x,f,cost):
    k,n,j=x.shape; l=[];d=[]
    for c in range(j):
        s=[sorted(a[:,c].tolist()) for a in x]
        def med(z):
            z=sorted(z);return (z[(k-1)//2]+z[k//2])/2
        a,b=med([v[0] for v in s]),med([v[-1] for v in s]); l.append(a);d.append(max(b-a,f[c]))
    return normalize(x,np.array(l),np.array(d),cost)

def protocol():
    rng=np.random.default_rng(20261215); rows=[]; cost=[1]; f=np.array([.02,.04,.03]); invalid=0
    for k,n,t in product([3,4,7,12,32],[2,35,100],range(40)):
        x=rng.normal(size=(k,n,3)); mode=t%4
        if mode==1: x[0,0,:]+=1e4
        if mode==2: x[:,:,0]*=1e-7
        if mode==3: x[:,:,0]=.125
        reports=local_reports(x);rng.shuffle(reports)
        l,d=coordinator(reports,k,3,f); y=normalize(x,l,d,cost); z=direct(x,f,cost)
        a=2.**rng.integers(-3,4,size=3);b=rng.uniform(-2,2,size=3)
        xx=x*a+b; ll,dd=coordinator(local_reports(xx),k,3,f*a); yy=normalize(xx,ll,dd,cost)
        rows.append(dict(K=k,n=n,trial=t,mode=mode,zero_range=bool(np.any(np.median(x.max(1),0)==np.median(x.min(1),0))),max_error=np.max(abs(y-z)),affine_error=np.max(abs(y-yy))))
    r=local_reports(np.zeros((3,2,3))); variants=[]
    variants.append((r[:-1],f)); variants.append(([r[0],r[0],r[2]],f))
    for field,val in [('cycle','bad'),('schema','bad'),('lower',[float('nan'),0,0]),('lower',[1,0,0]),('upper',[0,0])]:
        q=deepcopy(r);q[0][field]=val;variants.append((q,f))
    variants.append((r,[0,.02,.02]))
    for q,ff in variants:
        try: coordinator(q,3,3,ff)
        except ValueError: invalid+=1
    df=pd.DataFrame(rows);df.to_csv(P/'protocol.csv',index=False);print('PROTOCOL',len(df),df.zero_range.sum(),df.max_error.max(),df.affine_error.max(),invalid,flush=True)
    assert df.max_error.max()==0 and df.affine_error.max()<1e-12 and invalid==8

def serial():
    rng=np.random.default_rng(2026121508);rows=[]
    def size(o):return len(json.dumps(o,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode('utf-8'))
    for k,n,t in product([3,7,12],[5,35,100,500],range(10)):
        x=rng.normal(size=(k,n,3)); r=local_reports(x);l,d=coordinator(r,k,3,[.02]*3)
        s=p=0
        for a,rr in zip(x,r):
            meta={key:rr[key] for key in ('source','cycle','schema')}
            back=dict(meta,lower=l.tolist(),range=d.tolist()); s+=size(rr)+size(back);p+=size(dict(meta,matrix=a.tolist()))+size(back)
        rows.append(dict(K=k,n=n,trial=t,summary_bytes=s,pooled_bytes=p,ratio=p/s))
    df=pd.DataFrame(rows);df.to_csv(P/'serialization.csv',index=False);print('SERIAL',df.groupby('n').ratio.agg(['median','min','max']).to_string(),flush=True);print(df[(df.K==3)&(df.n==35)][['summary_bytes','pooled_bytes','ratio']].median(),flush=True)

def adaptive(y):
    k=y.shape[0]; mask=~np.eye(k,dtype=bool); w=mask.astype(float)/(k-1); f=min(.05,.5/(k-1))
    for it in range(1,101):
        dist=np.abs(y[:,None]-y[None,:]).mean(axis=(2,3)); u=w*np.exp(-50*dist);u/=u.sum(1,keepdims=True);w=(1-(k-1)*f)*u+f*mask
        y=.7*y+.3*np.einsum('ij,jab->iab',w,y)
        if np.ptp(y,axis=0).max()<=.01:break
    return y.mean(0),it,bool(np.ptp(y,axis=0).max()<=.01)

def winner(y):
    w=np.array([.4,.35,.25]);u=-np.max((y.max(0)-y)*w,axis=1); s=y@w; idx=np.lexsort((np.arange(len(y)),-s,-u))[0];return idx,u

def measured():
    rng=np.random.default_rng(2026121507); data=load_wine().data[:,[0,4,12]];perm=rng.permutation(len(data)); cal=data[perm[:60]]; test=data[perm[60:]]; spans=np.ptp(cal,axis=0);test=(test-cal.min(0))/spans;print('WINE SPANS',spans,flush=True);rows=[]
    for k,cond,t in product([3,7],['clean','spike','shift','collapse'],range(30)):
        raw=test[rng.choice(len(test),35,replace=False)]; ref=(raw-raw.min(0))/np.ptp(raw,axis=0);ref[:,1]=1-ref[:,1]; refwin,util=winner(ref)
        x=raw[None]+rng.uniform(-.04,.04,size=(k,1,3))+rng.normal(0,.004,size=(k,35,3)); reliable=np.ones(k,dtype=bool)
        if cond!='clean':
            idx=rng.choice(k,(k-1)//2,replace=False);reliable[idx]=False
            if cond=='spike':
                for i in idx:
                    for j in range(3):x[i,rng.integers(35),j]+=rng.choice([-1,1])*5
            elif cond=='shift':x[idx]+=rng.choice([-1,1],size=3)*2
            else:x[idx]=raw.min(0)+rng.uniform(.25,.75,size=3)*np.ptp(raw,axis=0)
        ml=np.median(x.min(1),0);mu=np.median(x.max(1),0)
        q=np.quantile(x.reshape(-1,3),[.1,.9],axis=0);lq=np.median(np.quantile(x,[.1,.9],axis=1),axis=1)
        for name,l,u,reg in [('Global min–max',x.min((0,1)),x.max((0,1)),False),('Median extrema',ml,mu,False),('Regularized median',ml,mu,True),('Pooled quantiles',*q,False),('Median local quantiles',*lq,False)]:
            d=u-l; active=bool(reg and np.any(d<.02)); denom=np.maximum(d,.02) if reg else np.where(d>0,d,1);y=np.clip((x-l)/denom,0,1)
            if not reg:y[:,:,d==0]=1
            y[:,:,1]=1-y[:,:,1];mae=np.abs(y[reliable]-ref).mean(); avg,it,ok=adaptive(y);win,_=winner(avg)
            rows.append(dict(K=k,condition=cond,trial=t,method=name,mae=mae,retained=int(win==refwin),regret=float(util[refwin]-util[win]),active=active,it=it,converged=ok))
    df=pd.DataFrame(rows);df.to_csv(P/'measured.csv',index=False);print('WINE ALL',df.groupby('method')[['mae','retained','regret','active','converged']].mean().to_string(),flush=True);print('WINE NONCLEAN',df[df.condition!='clean'].groupby('method')[['mae','retained','regret']].mean().to_string(),flush=True);print('COUNTS',df.pivot_table(index='condition',columns='method',values='retained',aggfunc='sum').to_string(),flush=True)
    a=df[df.method=='Regularized median'].set_index(['K','condition','trial']);b=df[df.method=='Global min–max'].set_index(['K','condition','trial']);print('DISCORDANCES',pd.DataFrame({'only_med':(a.retained>b.retained),'only_global':(a.retained<b.retained)}).groupby('condition').sum(),flush=True)
if __name__=='__main__':protocol();serial();measured()
