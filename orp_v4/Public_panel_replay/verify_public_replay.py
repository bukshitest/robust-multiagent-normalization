"""Verify a replay against the original public-panel outputs and expected design.
Usage: python verify_public_replay.py ORIGINAL_REPO REPLAY_DIR [MANUSCRIPT]
Requires numpy, pandas; optional python-docx for the Table S5 check (third argument: ORP_Supplementary_Text.docx).
"""
import hashlib,json,sys
from pathlib import Path
import numpy as np,pandas as pd
repo,rd=map(Path,sys.argv[1:3])
arc=repo/'archive_extension'
out={}
a=pd.read_csv(arc/'panels_summary.csv')
b=pd.read_csv(rd/'panels_summary.csv')
keys=['dataset','condition','method'];cols=list(a.columns[3:])
a=a.set_index(keys).sort_index();b=b.set_index(keys).sort_index()
assert a.index.equals(b.index)
diff=(a[cols]-b[cols]).abs()
out['summary']={'rows':len(b),'max_absolute_difference':{k:float(v) for k,v in diff.max().items()},'all_close_1e-12':bool((diff<=1e-12).all().all())}
z1=pd.read_csv(arc/'panels_zero_range.csv').sort_values(['dataset','condition','K']).reset_index(drop=True)
z2=pd.read_csv(rd/'panels_zero_range.csv').sort_values(['dataset','condition','K']).reset_index(drop=True)
out['zero_range']={'rows':len(z2),'exact_match':z1.equals(z2),'clean_zero_panels':int(z2[z2.condition=='clean'].zero.sum())}
c1=pd.read_csv(arc/'panels_contrasts.csv').sort_values(['cond','ds','vs']).reset_index(drop=True)
c2=pd.read_csv(rd/'panels_contrasts.csv').sort_values(['cond','ds','vs']).reset_index(drop=True)
out['contrasts']={'rows':len(c2),'exact_match_at_reported_precision':c1.equals(c2),'changed_rows':int((c1!=c2).any(axis=1).sum())}
r=pd.read_csv(rd/'panels.csv.gz')
assert len(r)==594000 and not r.duplicated(['dataset','K','trial','condition','method']).any()
n=r[['dataset','K','trial']].drop_duplicates()
assert len(n)==22000
out['design']={'distinct_sample_draws':int(len(n)),'per_dataset':{k:int(v) for k,v in n.groupby('dataset').size().items()},'conditions':int(r.condition.nunique()),'methods':int(r.method.nunique()),'method_condition_rows':int(len(r)),'nonfinite_mae_or_regret':int((~np.isfinite(r[['mae','regret']])).sum().sum())}
counts=r.pivot_table(index=['dataset','condition'],columns='method',values='retained',aggfunc='mean')
dr=100*(counts['Regularized median']-counts['Median extrema'])
pooled=r.groupby(['condition','method']).retained.mean().unstack()
out['floor_retention']={'max_abs_dataset_condition_pp':float(dr.abs().max()),'max_abs_pooled_pp':float((100*(pooled['Regularized median']-pooled['Median extrema'])).abs().max())}
t=[]
for ds in ['Televisions','Chocolates','Creams','Perfumes']:
 for m,title in [('Global min-max','Min–max'),('Trimmed min-max','Trimmed min–max'),('Regularized median','Median endpoints, floor')]:
  vals=[]
  for cond in ['clean','unit error']:
   row=b.loc[(ds,cond,m)]
   vals.append(f'{row.retained*100:.2f} / {row.regret:.4f}')
  t.append([ds,title,*vals])
pd.DataFrame(t,columns=['Panel','Scale','As recorded','Tenfold error']).to_csv(rd/'table6_recomputed.csv',index=False)
if len(sys.argv)>3:
 from docx import Document
 d=Document(sys.argv[3]);actual=[];ds=''
 for row in d.tables[4].rows[1:]:
  vals=[c.text for c in row.cells]
  ds=vals[0] or ds
  actual.append([ds,*vals[1:]])
 out['manuscript_table8']={'cells_matched':sum(a==b for r1,r2 in zip(t,actual) for a,b in zip(r1[2:],r2[2:])),'cells_total':24,'exact_match_at_reported_precision':t==actual}
out['sha256']={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [rd/'panels.csv.gz',rd/'panels_summary.csv',rd/'panels_contrasts.csv',rd/'panels_zero_range.csv']}
(rd/'replay_verification.json').write_text(json.dumps(out,indent=2),encoding='utf-8')
print(json.dumps(out,indent=2))
