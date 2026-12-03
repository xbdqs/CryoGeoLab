"""Matched legacy freeze cases and pressure-head verification; no empirical calibration."""
import argparse,json,time
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
import numpy as np
import pandas as pd
from .pressure1d import PressureSoil,PressureColumn
from .hydrothermal1d import Boundary
from .hydrothermal_benchmark import budget

def freeze(task):
    scheme,n,dt,variable=task;s=PressureSoil();c=PressureColumn(.3,n,s,scheme=scheme,variable=variable)
    h=s.from_water(np.full(n,.25));t=np.full(n,2.);d=[];elapsed=0;start=time.perf_counter();row=dict(scheme=scheme,cells=n,dt_s=dt,variable=variable)
    for j in range(48*3600//dt):
        try:h,t,dd=c.advance(h,t,dt,Boundary(-3),Boundary(2));d.append(dd);elapsed+=dt
        except (RuntimeError,ValueError) as exc:return dict(**row,status='failed',message=str(exc),elapsed_h=elapsed/3600,seconds=time.perf_counter()-start),[]
    w,l,i,hl,k,H=s.pressure_state(h,t);row.update(status='ok',message='',elapsed_h=48,seconds=time.perf_counter()-start,upper_water_change_mm=float(np.sum(w[:n//2]-.25)*c.dz*1000),ice_equiv_mm=float(i.sum()*c.dz*1000),mean_T_C=float(t.mean()),max_final_water=float(w.max()),max_pressure_head_m=float(h.max()),rejected_steps=sum(x['rejected_steps'] for x in d),backtracks=sum(x['backtracks'] for x in d),min_dt_s=min(x['min_dt_s'] for x in d),max_residual=max(x['max_residual'] for x in d),**budget(d))
    prof=[dict(**{k:row[k] for k in ('scheme','cells','dt_s','variable')},depth_m=z,total_water=a,temperature_C=b,pressure_head_m=hh,liquid_water=ll,ice_equiv=ii) for z,a,b,hh,ll,ii in zip(c.z,w,t,h,l,i)]
    return row,prof

def saturated():
    rows=[]
    for scheme in ('harmonic','logarithmic','split_path'):
        s=PressureSoil();c=PressureColumn(.3,20,s,scheme=scheme)
        for case,h,flux in [('hydrostatic',1+c.z,0.),('throughflow',np.full(20,1.),s.ks)]:
            t=np.full(20,2.);a,b,d=c.advance(h,t,900,Boundary(2,flux),Boundary(2,flux));rows.append(dict(case=case,scheme=scheme,max_head_error_m=float(np.max(np.abs(a-h))),max_temp_error_C=float(np.max(np.abs(b-t))),water_residual_m=d['water_change_m']-d['water_boundary_m'],energy_residual_J_m2=d['energy_change_J_m2']-d['energy_boundary_J_m2']))
    s=PressureSoil(ks=0);c=PressureColumn(.2,2,s,scheme='harmonic',advection=False);h=np.array([1.,1.]);t=np.full(2,2.);q=1e-8;dt=600
    a,b,d=c.advance(h,t,dt,Boundary(2,q),Boundary(2));exact=h.copy();exact[0]+=q*dt/(c.dz*s.specific_storage)
    rows.append(dict(case='storage_injection',scheme='harmonic',max_head_error_m=float(np.max(np.abs(a-exact))),max_temp_error_C=np.nan,water_residual_m=d['water_change_m']-d['water_boundary_m'],energy_residual_J_m2=d['energy_change_J_m2']-d['energy_boundary_J_m2']))
    return pd.DataFrame(rows)


def transient_saturated():
    # Warm-equivalent saturated diffusion at T=0, no gravity, insulated/impermeable boundaries.
    rows=[]
    for n,dt in [(20,.2),(40,.1),(80,.05)]:
        s=PressureSoil();c=PressureColumn(1,n,s,gravity=False,scheme='split_path');h=1+.2*np.cos(np.pi*c.z);t=np.zeros(n);ds=[]
        for j in range(round(10/dt)):
            h,t,d=c.step(h,t,dt,Boundary(),Boundary(),tol=1e-11);ds.append(d)
        exact=1+.2*np.cos(np.pi*c.z)*np.exp(-np.pi**2*s.ks/s.specific_storage*10)
        rows.append(dict(cells=n,dt_s=dt,pressure_rmse_m=float(np.sqrt(np.mean((h-exact)**2))),max_abs_temperature_C=float(np.max(np.abs(t))),**budget(ds)))
    return pd.DataFrame(rows)

def main(out,workers,extended=False):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    tasks=[(s,n,900,v) for s,n in [('logarithmic',20),('logarithmic',40),('split_path',20),('path',160),('arithmetic',160)] for v in ('water','pressure')]
    tasks += [('split_path',n,450,'pressure') for n in (80,160,320)]
    tasks += [('harmonic',80,900,'pressure'),('geometric',80,900,'pressure')]
    if extended:tasks += [('split_path',640,450,'pressure'),('split_path',320,225,'pressure'),('split_path',160,225,'pressure')]
    rows=[];prof=[]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        fs={ex.submit(freeze,t):t for t in tasks}
        for f in as_completed(fs):
            r,p=f.result();rows.append(r);prof.extend(p);print(r['scheme'],r['cells'],r['dt_s'],r['variable'],r['status'],r.get('upper_water_change_mm'),r.get('message'),flush=True)
            pd.DataFrame(rows).sort_values(['scheme','cells','dt_s','variable']).to_csv(out/'pressure_scores.csv',index=False)
            if prof:pd.DataFrame(prof).sort_values(['scheme','cells','dt_s','variable','depth_m']).to_csv(out/'pressure_profiles.csv',index=False)
    a=pd.DataFrame(rows);b=saturated();b.to_csv(out/'saturated_checks.csv',index=False);tr=transient_saturated();tr.to_csv(out/'saturated_transient.csv',index=False);g=a[a.status=='ok'];summary=dict(version='0.8.2',cases=len(a),success=len(g),failed=len(a)-len(g),max_water_residual_m=float(g.water_residual_m.abs().max()),max_relative_energy_residual=float(g.relative_energy_residual.max()),saturated_checks=len(b),max_saturated_head_error_m=float(b.max_head_error_m.max()),saturated_transient_finest_rmse_m=float(tr.iloc[-1].pressure_rmse_m))
    (out/'summary_v082.json').write_text(json.dumps(summary,indent=2));print(summary,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--workers',type=int,default=4);p.add_argument('--extended',action='store_true');a=p.parse_args();main(a.out,a.workers,a.extended)
