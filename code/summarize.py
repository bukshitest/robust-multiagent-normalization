from pathlib import Path
import pandas as pd
P=Path(__file__).parent
T=P/'tables'; T.mkdir(exist_ok=True)
a=pd.read_csv(P/'synthetic_test.csv'); b=a[a.aggregation=='Adaptive'];m=b[b.regime==1]
metrics=['mae','retained','regret']
def save(d,n):d.to_csv(T/n)
save(b.groupby(['method','regime'])[metrics].mean(),'table03.csv')
save(m.groupby('method')[['drift','pair_drift','trust_tv','boundary']].mean(),'table04.csv')
save(pd.read_csv(P/'synthetic_bootstrap.csv').set_index(['subset','method','metric']),'table05.csv')
save(a[a.regime==1].groupby(['method','aggregation'])[['retained','regret']].mean(),'table06.csv')
save(b[(b.regime==2)&(b.pattern=='collapse')].groupby('method')[['zero']+metrics].mean(),'table07.csv')
w=pd.read_csv(P/'measured.csv');save(w.groupby('method')[metrics].mean().join(w[w.condition!='clean'].groupby('method')[metrics].mean(),rsuffix='_nonclean'),'table08.csv')
x=pd.concat([a,pd.read_csv(P/'v16_test.csv')],ignore_index=True);save(x[x.regime==1].groupby(['method','aggregation'])[metrics].mean(),'table09.csv')
save(pd.read_csv(P/'v16_bootstrap.csv').set_index(['method','metric']),'table10.csv')
s=pd.read_csv(P/'v16_sensitivity.csv');save(s[s.regime==1].groupby('floor')[metrics+['activation']].mean(),'table11.csv')
c=pd.read_csv(P/'v16_collapse.csv');save(c[c.floor.isin([0,.02])].groupby(['ratio','floor'])[['mae','drift','max_drift','contrast']].mean(),'table12.csv')
