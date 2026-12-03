"""48 h fixed schedule audit. No tolerance fallback; failures remain failures."""
import argparse,json,hashlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from .replay_v084 import run,END
from .finalize_v084 import compare

def audit_case(args):
    schedule,out,tol,perturb=args
    tag=f'tol{tol:.0e}_'+('perturbed' if perturb else 'fixed')
    s,trace,p,_=run('fixed',schedule,perturb,tol)
    s.update(tag=tag,tolerance=tol,schedule_steps=len(schedule),max_scaled_residual=float(trace.max_residual.max()) if len(trace) else None)
    for col in ('water_residual_m','energy_residual_J_m2'):
        s[col+'_cumulative_abs']=float(abs(trace[col].sum())) if len(trace) else None
        s[col+'_step_abs_sum']=float(abs(trace[col]).sum()) if len(trace) else None
    s['relative_energy_budget']=float(abs(trace.energy_residual_J_m2.sum())/max(abs(trace.energy_boundary_J_m2).sum(),1.)) if len(trace) else None
    if s['status']=='ok' and (s['steps']!=len(schedule) or abs(s['elapsed_s']-END)>1e-6):raise RuntimeError('incomplete successful schedule')
    trace.to_csv(out/f'{tag}_trace.csv',index=False);p.to_csv(out/f'{tag}_profiles.csv',index=False)
    (out/f'{tag}_status.json').write_text(json.dumps(s,indent=2));print(s,flush=True)
    return s

def main(schedule,out,reference,workers):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);schedule=Path(schedule);dt=pd.read_csv(schedule).dt_s.to_numpy()
    if len(dt)==0 or not np.isfinite(dt).all() or np.any(dt<=0) or abs(sum(dt)-END)>1e-6:raise ValueError('invalid schedule')
    jobs=[(dt,out,t,p) for t in (1e-9,1e-8) for p in (0.,1e-12)]
    with ProcessPoolExecutor(max_workers=workers) as pool: scores=list(pool.map(audit_case,jobs))
    report(out,reference,schedule,scores)

def report(out,reference,schedule,scores):
    out=Path(out);schedule=Path(schedule)
    pd.DataFrame(scores).to_csv(out/'repair_scores.csv',index=False)
    rows=[]
    for s in scores:
        p=out/(s['tag']+'_profiles.csv')
        if p.exists():rows+=compare(reference,p,s['tag']+'_vs_archived')
    for t in (1e-9,1e-8):
        tag=f'tol{t:.0e}_';a=out/(tag+'fixed_profiles.csv');b=out/(tag+'perturbed_profiles.csv')
        if a.exists() and b.exists():rows+=compare(a,b,tag+'perturbed_vs_fixed')
    cols=['comparison','time_s','matched_cells']+[v+'_'+k for v in ('w','T','liquid','ice','h') for k in ('max_abs','rmse')]
    pd.DataFrame(rows,columns=cols).to_csv(out/'repair_comparison.csv',index=False)
    (out/'repair_summary.json').write_text(json.dumps(dict(version='0.8.4.1',schedule_sha256=hashlib.sha256(schedule.read_bytes()).hexdigest(),scores=scores),indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--schedule',required=True);p.add_argument('--out',required=True);p.add_argument('--reference',required=True);p.add_argument('--workers',type=int,default=4);a=p.parse_args();main(a.schedule,a.out,a.reference,a.workers)
