"""Additional fixed-temperature resistance closure comparisons."""
import argparse
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np,pandas as pd
from .monotone1d import SeriesKirchhoffColumn,SmoothSoil
from . import monotone_benchmark as b
def series_audit(out):
    rng=np.random.default_rng(830);n=4000;h=-np.exp(rng.uniform(np.log(.05),np.log(50),(n,2)));t=rng.uniform(-3,2,(n,2));t[:n//4]=rng.uniform(-3,-.01,(n//4,2));t[n//4:n//2]=rng.uniform(.01,2,(n//4,2));d=1e-5;rows=[]
    for order in (12,24,48):
        c=b.make('series',160,order);a=h.copy();m=h.copy();a[:,0]+=d;m[:,0]-=d;dl=(b.faces(c,a,t)-b.faces(c,m,t))/(2*d);a=h.copy();m=h.copy();a[:,1]+=d;m[:,1]-=d;dr=(b.faces(c,a,t)-b.faces(c,m,t))/(2*d);bad=(dl< -1e-12)|(dr>1e-12)
        rows.append(dict(scheme='series',order=order,group='all',faces=n,violations=int(bad.sum()),fraction=float(bad.mean()),min_left_derivative=float(dl.min()),max_right_derivative=float(dr.max())))
    pd.DataFrame(rows).to_csv(Path(out)/'series_monotonicity.csv',index=False)
def main(out,workers):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);series_audit(out)
    tasks=[(s,n,450,24,0,7,'adaptive',48) for s,n in [('series',40),('series',80),('series',160),('series',320),('kirchhoff',80),('kirchhoff',320)]]
    rows=[];p=[]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for f in as_completed([ex.submit(b.freeze,t) for t in tasks]):
            r,x=f.result();rows.append(r);p.extend(x);print(r,flush=True);pd.DataFrame(rows).sort_values(b.KEYS).to_csv(out/'series_scores.csv',index=False)
            if p:pd.DataFrame(p).sort_values(b.KEYS+['depth_m']).to_csv(out/'series_profiles.csv',index=False)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--workers',type=int,default=4);a=p.parse_args();main(a.out,a.workers)
