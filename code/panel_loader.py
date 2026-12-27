"""Loader for public multi-assessor panels (CRAN packages lmerTest and SensoMineR)."""
import pyreadr,numpy as np,os
D=os.environ.get('PANEL_DATA',str(__import__('pathlib').Path(__file__).resolve().parent/'panel_data'))
def _cube(T,a,p,cr,rep=None):
    T=T.dropna(subset=cr)
    G=T.groupby([a,p],observed=True)[cr].mean()
    A=sorted(T[a].astype(str).unique()); 
    T=T.assign(_a=T[a].astype(str),_p=T[p].astype(str)); G=T.groupby(['_a','_p'],observed=True)[cr].mean()
    P=sorted(T._p.unique()); keep=[i for i in sorted(T._a.unique()) if all((i,q) in G.index for q in P)]
    return np.array([[G.loc[(i,q)].to_numpy(float) for q in P] for i in keep])
