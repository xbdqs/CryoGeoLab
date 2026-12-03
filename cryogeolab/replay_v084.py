"""High-resolution 48 h schedule recording and strict replay, no fallback in replay."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from .monotone_benchmark import make
from .hydrothermal1d import Boundary

N=320;DT=450.;END=48*3600.;ORDER=24;SCHEME='split_path'
TRACE_COLUMNS=['step','time_s','dt_s','upper_water_change_mm','max_water','max_residual','peak_depth_m','cold_boundary_flux_m_s','max_abs_water_flux_m_s','water_residual_m','energy_residual_J_m2','energy_boundary_J_m2']
PROFILE_COLUMNS=['time_s','depth_m','h','T','w','liquid','ice']

def run(mode,steps=None,perturb=0.,tol=1e-9):
    c=make(SCHEME,N,ORDER);h=c.soil.from_water(np.full(N,.25));t=np.full(N,2.);h[0]+=perturb;top=Boundary(-3);bottom=Boundary(2);accepted=[];rows=[];profiles=[];time=0.;orig=c.step
    def record(a,b,dt,top,bottom,*args,**kw):
        nonlocal time
        a,b,d=orig(a,b,dt,top,bottom,*args,tol=tol,**kw);time+=dt;accepted.append(dt)
        w,l,i,hl,k,H=c.soil.pressure_state(a,b);q,f,*_=c.fluxes(a,b,top,bottom)
        rows.append(dict(step=len(accepted)-1,time_s=time,dt_s=dt,upper_water_change_mm=float(np.sum(w[:N//2]-.25)*c.dz*1000),max_water=float(w.max()),max_residual=d['max_residual'],peak_depth_m=float(c.z[np.argmax(w)]),cold_boundary_flux_m_s=float(q[1]),max_abs_water_flux_m_s=float(abs(q).max()),water_residual_m=d['water_change_m']-d['water_boundary_m'],energy_residual_J_m2=d['energy_change_J_m2']-d['energy_boundary_J_m2'],energy_boundary_J_m2=d['energy_boundary_J_m2']))
        if any(abs(time-v)<1e-7 for v in (3600,21600,43200,86400,172800)):
            profiles.extend(dict(time_s=time,depth_m=z,h=hh,T=tt,w=ww,liquid=ll,ice=ii) for z,hh,tt,ww,ll,ii in zip(c.z,a,b,w,l,i))
        return a,b,d
    c.step=record;status='ok';message=''
    try:
        if mode=='adaptive':
            for _ in range(round(END/DT)):h,t,_=c.advance(h,t,DT,top,bottom)
        else:
            for dt in steps:h,t,_=c.step(h,t,float(dt),top,bottom)
    except RuntimeError as e:status='failed';message=str(e)
    return dict(mode=mode,perturbation_m=perturb,status=status,message=message,steps=len(accepted),elapsed_s=time),pd.DataFrame(rows,columns=TRACE_COLUMNS),pd.DataFrame(profiles,columns=PROFILE_COLUMNS),accepted

def main(out,schedule=None,perturb=0.):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    if schedule is None:
        s,trace,p,steps=run('adaptive');trace.to_csv(out/'adaptive_trace.csv',index=False);p.to_csv(out/'adaptive_profiles.csv',index=False)
        pd.DataFrame(dict(step=np.arange(len(steps)),dt_s=steps)).to_csv(out/'schedule_320.csv',index=False)
        (out/'adaptive_status.json').write_text(json.dumps(s,indent=2));print(s,flush=True)
    else:
        steps=pd.read_csv(schedule).dt_s.to_numpy();
        if len(steps)==0 or not np.isfinite(steps).all() or np.any(steps<=0) or abs(sum(steps)-END)>1e-6:raise ValueError('invalid schedule')
        s,trace,p,_=run('fixed',steps,perturb);tag='perturbed' if perturb else 'fixed';trace.to_csv(out/f'{tag}_trace.csv',index=False);p.to_csv(out/f'{tag}_profiles.csv',index=False);(out/f'{tag}_status.json').write_text(json.dumps(s,indent=2));print(s,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--schedule');p.add_argument('--perturb',type=float,default=0.);a=p.parse_args();main(a.out,a.schedule,a.perturb)
