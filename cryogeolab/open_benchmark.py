"""Open-boundary experiments and separate published thermal benchmarks."""
import argparse,json,time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from .open1d import OpenBoundary,OpenColumn
from .dynamic_benchmark import setup
from .adaptive1d import integrate,ErrorControl,front_depth
from .interfrost1d import ThermalFV,ThermalLaw,t1_law,t1_exact,th1_reference

def open_trial(task):
    mode,n=task;s=setup('dynamic');length=.1;c=OpenColumn(length,n,s,scheme='split_path',order=24);h=s.from_water(np.full(n,.25));t=np.full(n,2.)
    top=OpenBoundary(-3);bottom={'closed':OpenBoundary(2),'flux_cold':OpenBoundary(2,'flux',-2e-7,inflow_temperature=2),'flux_warm':OpenBoundary(2,'flux',-2e-7,inflow_temperature=8),'head':OpenBoundary(2,'head',head=-.7,inflow_temperature=2),'drain':OpenBoundary(2,'free_drainage')}[mode]
    start=time.perf_counter();status,p,tr,bud=integrate(c,h,t,7200.,lambda _: (top,bottom),ErrorControl(),initial_dt=30.,checkpoints=(300,1800,3600,7200));key=dict(mode=mode,cells=n);rows=[]
    for ti,h,t in p:
        w,l,i,_,_,H=s.pressure_state(h,t);f,k,cap=s.thermal_state(w,l)
        rows.extend(dict(**key,time_s=ti,z_m=z,T_C=tt,head_m=hh,w=ww,liquid=ll,ice_equiv=ii,air=aa,k=kk) for z,tt,hh,ww,ll,ii,aa,kk in zip(c.z,t,h,w,l,i,f[:,3],k))
    sums={k:sum(d[k] for d in bud) for k in ('water_change_m','water_boundary_m','energy_change_J_m2','energy_boundary_J_m2')};r=dict(**key,**status,seconds=time.perf_counter()-start,**sums,water_residual_m=sums['water_change_m']-sums['water_boundary_m'],energy_residual_J_m2=sums['energy_change_J_m2']-sums['energy_boundary_J_m2'],relative_energy_residual=abs(sums['energy_change_J_m2']-sums['energy_boundary_J_m2'])/max(abs(sums['energy_boundary_J_m2']),1),accepted=sum(x['accepted'] for x in tr),rejected=sum(not x['accepted'] for x in tr))
    if p:
        ti,h,t=p[-1];w,l,i,*_=s.pressure_state(h,t);f,*_=s.thermal_state(w,l);q,_,_,_=c.fluxes(h,t,top,bottom);r.update(last_snapshot_s=ti,front_mm=1000*front_depth(c.z,t,length,-3,2),ice_mm=1000*i.sum()*c.dz,upper_gain_mm=1000*(w[:n//2]-.25).sum()*c.dz,min_air=float(f[:,3].min()),final_bottom_flux=q[-1])
    return r,rows,[dict(**key,**x) for x in tr]

def benchmark_trial(task):
    case,value,n,dt=task;key=dict(case=case,parameter=value,cells=n,dt_s=dt);rows=[];profiles=[]
    if case=='T1':
        law=t1_law(value);c=ThermalFV(6.,n,law);end=172800.;H=law.enthalpy(np.full(n,4.));top,bottom=-6.,4.;stops=[86400.]
    else:
        k=2.639 # illustrative frozen conductivity; sharp reference has no frozen thermal gradient.
        law=ThermalLaw(0,167e6,[k/1.205e-6,3.201e6,3.201e6],[k,k,1.839]);c=ThermalFV(2.,n,law,value/(365.25*86400)*4.182e6);end=20*86400.;H=np.zeros(n);top,bottom=1.,0.;stops=[d*86400. for d in [1,2,5,10,15]]
    for t,h,r,e,steps,rejected in c.run(H,end,dt,top,bottom,stops):
        T,_,fraction=law.state(h);row=dict(**key,time_s=t,energy_residual_J_m2=r,relative_energy_residual=abs(r)/max(1,e),steps=steps,rejected=rejected)
        if case=='T1':
            exact,s1,s2=t1_exact(c.z,t,value);zz=np.r_[0,c.z,6];tt=np.r_[top,T,bottom];num1=np.interp(value,tt,zz);num2=np.interp(0,tt,zz);row.update(temperature_rmse_C=float(np.sqrt(np.mean((T-exact)**2))),solidus_m=num1,solidus_reference_m=s1,liquidus_m=num2,liquidus_reference_m=s2);profiles.extend(dict(**key,time_s=t,z_m=z,T_C=a,reference_C=b,phase_fraction=f) for z,a,b,f in zip(c.z,T,exact,fraction))
        else:
            ref=th1_reference(t,value);m=float(fraction.sum()*c.dz);full=np.flatnonzero(fraction>=1-1e-9);partial=np.flatnonzero(fraction>1e-9);lo=(full[-1]+1)*c.dz if len(full) else 0.;hi=(partial[-1]+1)*c.dz if len(partial) else 0.;row.update(thaw_equivalent_m=m,reference_m=ref,front_error_m=m-ref,full_cell_extent_m=lo,partial_cell_extent_m=hi);profiles.extend(dict(**key,time_s=t,z_m=z,T_C=a,phase_fraction=f) for z,a,f in zip(c.z,T,fraction))
        rows.append(row)
    return rows,profiles

def main(out,workers):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);tasks=[(m,40) for m in ('closed','flux_cold','flux_warm','head','drain')]+[(m,80) for m in ('closed','head')];r=[];p=[];tr=[]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for a,b,c in ex.map(open_trial,tasks):r.append(a);p.extend(b);tr.extend(c);print(a,flush=True)
    pd.DataFrame(r).to_csv(out/'open_scores.csv',index=False);pd.DataFrame(p).to_csv(out/'open_profiles.csv',index=False);pd.DataFrame(tr).to_csv(out/'open_trace.csv',index=False)
    tasks=[('T1',tm,n,dt) for tm in (-.1,-1.,-4.) for n,dt in [(300,300.),(600,150.)]]+[('TH1',v,n,dt) for v in (10,100) for n,dt in [(200,900.),(400,450.)]];b=[];bp=[]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for a,c in ex.map(benchmark_trial,tasks):b.extend(a);bp.extend(c);print(a[-1],flush=True)
    pd.DataFrame(b).to_csv(out/'interfrost_scores.csv',index=False);pd.DataFrame(bp).to_csv(out/'interfrost_profiles.csv',index=False)
    (out/'summary_v087.json').write_text(json.dumps(dict(version='0.8.7',open_cases=len(r),open_success=sum(x['status']=='ok' for x in r),thermal_cases=len(tasks),thermal_checkpoints=len(b),open_profile_rows=len(p),thermal_profile_rows=len(bp)),indent=2))
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--out',required=True);a.add_argument('--workers',type=int,default=4);v=a.parse_args();main(v.out,v.workers)
