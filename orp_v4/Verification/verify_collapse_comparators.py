"""Replay original nine-rule collapse check using archived functions."""
import ast,sys,pathlib,os,numpy as np,pandas as pd,types
repo=pathlib.Path(sys.argv[1]).resolve();sys.path.insert(0,str(repo/'code'))
p=types.ModuleType('panels');p.np=np;p.pd=pd
source=ast.parse((repo/'code/panels.py').read_text())
body=[n for n in source.body if isinstance(n,ast.FunctionDef) and n.name in ('scales','nz','win') or isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id in ('W','NAMES') for t in n.targets)]
exec(compile(ast.Module(body=body,type_ignores=[]),'panels_subset','exec'),p.__dict__);sys.modules['panels']=p
exec(compile((repo/'code/collapse_all_methods.py').read_text(),'collapse_all_methods.py','exec'),{})
