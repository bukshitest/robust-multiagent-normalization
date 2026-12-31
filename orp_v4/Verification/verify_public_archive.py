"""Check the summary used by ORP Table S5; this is NOT a raw-data replay."""
import sys,pathlib,pandas as pd
repo=pathlib.Path(sys.argv[1]);out=pathlib.Path(sys.argv[2]);d=pd.read_csv(repo/'archive_extension/panels_summary.csv')
names=['Global min-max','Trimmed min-max','Regularized median']
data=['Televisions','Chocolates','Creams','Perfumes'];table=[]
for ds in data:
 for m in names:
  a=d[(d.dataset==ds)&(d.method==m)].set_index('condition')
  table.append([ds,m,*[f'{100*a.loc[c,"retained"]:.2f} / {a.loc[c,"regret"]:.4f}' for c in ('clean','unit error')]])
res=pd.DataFrame(table,columns=['Panel','Scale','As recorded','Tenfold error'])
print(res.to_string(index=False));res.to_csv(out/'public_panels_table6_archive_check.csv',index=False)
z=pd.read_csv(repo/'archive_extension/panels_zero_range.csv');assert z[z.condition=='clean'].zero.sum()==37
print('Clean zero range count = 37; not a raw data replay.')
