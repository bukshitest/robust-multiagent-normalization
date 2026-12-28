"""Recompute magnitude sweep without requiring optional R-reader dependency."""
import ast,sys,pathlib,os,numpy as np,pandas as pd,types
repo=pathlib.Path(sys.argv[1]).resolve();out=pathlib.Path(sys.argv[2]).resolve();out.mkdir(parents=True,exist_ok=True)
sys.path.insert(0,str(repo/'code'))
p=types.ModuleType('panels');p.np=np;p.pd=pd
source=ast.parse((repo/'code/panels.py').read_text())
body=[n for n in source.body if isinstance(n,ast.FunctionDef) and n.name in ('scales','nz','win') or isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id in ('W','NAMES') for t in n.targets)]
exec(compile(ast.Module(body=body,type_ignores=[]),'panels_subset','exec'),p.__dict__);sys.modules['panels']=p
os.chdir(out)
exec(compile((repo/'code/magnitude.py').read_text(),'magnitude.py','exec'),{})
r=pd.read_csv('magnitude.csv').groupby(['pattern','M','method'])[['mae','retained','regret']].mean()
a=pd.read_csv(repo/'archive_extension/magnitude_summary.csv').set_index(['pattern','M','method']).sort_index()
d=(r-a).abs().max();print('ROWS',len(r),'MAX DIFFERENCE',d.to_dict());assert r.index.equals(a.index) and d.max()<1e-10
r.to_csv(out/'magnitude_recomputed_summary.csv')
