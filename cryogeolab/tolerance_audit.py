"""Six-hour strict replay with altered nonlinear tolerance; experimental only."""
import argparse
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from .replay_v084 import run, PROFILE_COLUMNS

def case(args):
    steps,tol,perturb=args;s,trace,p,_=run('fixed',steps,perturb,tol)
    s.update(tolerance=tol,max_scaled_residual=float(trace.max_residual.max()) if len(trace) else np.nan)
    if len(p):p=p.assign(tolerance=tol,perturbation_m=perturb)
    return s,p

def main(schedule,out,workers):
    steps=pd.read_csv(schedule).dt_s.to_numpy();steps=steps[np.cumsum(steps)<=21600+1e-8]
    if abs(sum(steps)-21600)>1e-8:raise ValueError('schedule lacks six-hour checkpoint')
    with ProcessPoolExecutor(max_workers=workers) as pool:r=list(pool.map(case,[(steps,t,p) for t in (1e-10,1e-9,1e-8) for p in (0.,1e-12)]))
    out=Path(out);scores=pd.DataFrame([s for s,p in r]);scores.to_csv(out/'tolerance_scores.csv',index=False);parts=[p for s,p in r if len(p)];profiles=pd.concat(parts,ignore_index=True) if parts else pd.DataFrame(columns=PROFILE_COLUMNS+['tolerance','perturbation_m']);profiles.to_csv(out/'tolerance_profiles.csv',index=False)
    rows=[]
    for (tol,time),g in profiles.groupby(['tolerance','time_s']):
        a=g[g.perturbation_m==0].sort_values('depth_m');b=g[g.perturbation_m!=0].sort_values('depth_m')
        if len(a)==len(b)==320:rows.append(dict(tolerance=tol,time_s=time,water_max_abs=float(abs(a.w.to_numpy()-b.w.to_numpy()).max()),temperature_max_abs=float(abs(a['T'].to_numpy()-b['T'].to_numpy()).max())))
    # Use explicit columns: DataFrame.T is transpose, not temperature column.
    pd.DataFrame(rows,columns=['tolerance','time_s','water_max_abs','temperature_max_abs']).to_csv(out/'tolerance_comparison.csv',index=False);print(scores.to_string(index=False),flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--schedule',required=True);a.add_argument('--out',required=True);a.add_argument('--workers',type=int,default=4);v=a.parse_args();main(v.schedule,v.out,v.workers)
