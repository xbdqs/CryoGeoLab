"""Paired cooling test from hydrostatic initial conditions; no initial pressure-driven flow."""
import argparse,json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from .open1d import OpenBoundary,OpenColumn
from .dynamic_benchmark import setup
from .adaptive1d import integrate,ErrorControl,front_depth

def trial(mode):
    n=40;length=.04;s=setup('dynamic');c=OpenColumn(length,n,s,scheme='split_path',order=24);hb=float(s.from_water(.25));h=hb+c.z-length;t=np.full(n,2.);w0=s.storage(h);top=OpenBoundary(2 if mode=='warm_open' else -3);bottom=OpenBoundary(2) if mode=='cold_closed' else OpenBoundary(2,'head',head=hb,inflow_temperature=2);b=(top,bottom)
    q0,*_=c.fluxes(h,t,*b);status,prof,trace,bud=integrate(c,h,t,7200.,lambda _:b,ErrorControl(min_dt=.001),initial_dt=30.,checkpoints=(300,1800,3600,7200));p=[];r=dict(mode=mode,**status,cells=n,length_m=length,initial_max_flux_m_s=float(abs(q0).max()),accepted=sum(x['accepted'] for x in trace),rejected=sum(not x['accepted'] for x in trace));r.update({k:sum(d[k] for d in bud) for k in ('water_change_m','water_boundary_m','energy_change_J_m2','energy_boundary_J_m2')});r.update(water_residual_m=r['water_change_m']-r['water_boundary_m'],relative_energy_residual=abs(r['energy_change_J_m2']-r['energy_boundary_J_m2'])/max(1,abs(r['energy_boundary_J_m2'])))
    for ti,h,t in prof:
        w,l,i,*_=s.pressure_state(h,t);f,*_=s.thermal_state(w,l);q,*_=c.fluxes(h,t,*b);p.extend(dict(mode=mode,time_s=ti,z_m=z,T_C=tt,w=ww,w_initial=wi,ice_equiv=ii,air=aa,head_m=hh) for z,tt,ww,wi,ii,aa,hh in zip(c.z,t,w,w0,i,f[:,3],h))
    if prof:r.update(last_snapshot_s=ti,front_mm=1000*front_depth(c.z,t,length,top.temperature,bottom.temperature),ice_mm=1000*i.sum()*c.dz,upper_gain_mm=1000*(w[:n//2]-w0[:n//2]).sum()*c.dz,min_air=float(f[:,3].min()),final_bottom_flux=q[-1])
    return r,p,[dict(mode=mode,**x) for x in trace]
def main(out,workers):
    out=Path(out);out.mkdir(exist_ok=True,parents=True);a=[];b=[];c=[]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for r,p,t in ex.map(trial,['warm_open','cold_closed','cold_open']):a.append(r);b.extend(p);c.extend(t);print(r,flush=True)
    pd.DataFrame(a).to_csv(out/'hydrostatic_scores.csv',index=False);pd.DataFrame(b).to_csv(out/'hydrostatic_profiles.csv',index=False);pd.DataFrame(c).to_csv(out/'hydrostatic_trace.csv',index=False)
    (out/'hydrostatic_summary.json').write_text(json.dumps(dict(cases=len(a),success=sum(r['status']=='ok' for r in a),profiles=len(b),trace=len(c)),indent=2))
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--out',required=True);a.add_argument('--workers',type=int,default=3);v=a.parse_args();main(v.out,v.workers)
