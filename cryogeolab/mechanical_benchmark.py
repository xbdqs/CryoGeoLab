"""Coupled experiments, independent consolidation and archived settlement audit."""
import argparse,json,hashlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from scipy.linalg import solve_banded
from .dynamic_benchmark import setup
from .mechanical1d import MechanicalColumn,MechanicalLaw
from .mechanical_adaptive import integrate,MechanicalControl
from .open1d import OpenBoundary
from .adaptive1d import front_depth
from .consolidation import average_degree
from .settlement_benchmark import fit_stage
CASES=[('rigid_closed',20),('rigid_closed',40),('deform_closed',20),('deform_closed',40),('deform_open',20),('deform_open',40),('no_eigen_open',40),('loaded_open',40),('warm_open',40),('no_perm_feedback',40)]
def trial(task):
    mode,n=task;length=.04;s=setup('dynamic');hb=float(s.from_water(.25));z=(np.arange(n)+.5)*length/n;h=hb+z-length;t=np.full(n,2.)
    law=MechanicalLaw(rigid=mode.startswith('rigid'),eigen_factor=0 if mode=='no_eigen_open' else .5,load_pa=10000 if mode=='loaded_open' else 0,permeability_feedback=mode!='no_perm_feedback')
    c=MechanicalColumn(length,n,s,law,h);b=(OpenBoundary(2 if mode=='warm_open' else -3),OpenBoundary(2) if mode.endswith('closed') else OpenBoundary(2,'head',head=hb,inflow_temperature=2))
    initial=c.soil.state(h,t);_,edges0=c.geometry(initial)
    status,prof,trace,bud=integrate(c,h,t,1800.,b,MechanicalControl(min_dt=.001),checkpoints=(300,900,1800));r=dict(mode=mode,cells=n,**status,initial_height_m=edges0[-1],accepted=sum(x['accepted'] for x in trace),rejected=sum(not x['accepted'] for x in trace));p=[]
    for key in ('water_change_m','water_boundary_m','energy_change_J_m2','energy_boundary_J_m2'):r[key]=sum(d[key] for d in bud)
    r['water_residual_m']=r['water_change_m']-r['water_boundary_m'];r['energy_residual_J_m2']=r['energy_change_J_m2']-r['energy_boundary_J_m2'];r['relative_energy_residual']=abs(r['energy_residual_J_m2'])/max(1,abs(r['energy_boundary_J_m2']))
    for ti,hh,tt in prof:
        a=c.soil.state(hh,tt);zz,edges=c.geometry(a);disp=edges-edges0
        for i in range(n):p.append(dict(mode=mode,cells=n,time_s=ti,X_m=z[i],z_m=zz[i],head_m=hh[i],T_C=tt[i],W_ref=a['W'][i],liquid_ref=a['L'][i],ice_ref=a['I'][i],W_current=a['W'][i]/a['J'][i],J=a['J'][i],strain=a['e'][i],eigenstrain=a['eigen'][i],porosity=a['n'][i],air=a['f'][i,3],solid=a['f'][i,0],liquid_volume=a['f'][i,1],ice_volume=a['f'][i,2],stress_pa=a['stress'][i],H_ref=a['H'][i],K_m_s=a['K'][i],displacement_from_top_m=(disp[i]+disp[i+1])/2))
        r.update(final_height_m=edges[-1],height_change_mm=(edges[-1]-edges0[-1])*1000,eigen_height_mm=a['eigen'].sum()*c.dz*1000,ice_mm=a['I'].sum()*c.dz*1000,front_mm=front_depth(zz,tt,edges[-1],b[0].temperature,b[1].temperature)*1000,min_air=a['f'][:,3].min(),max_abs_strain=abs(a['e']).max(),max_stress_error_pa=abs(a['stress']-law.load_pa).max() if not law.rigid else np.nan)
    return r,p,[dict(mode=mode,cells=n,**x) for x in trace]
def consolidation_case(n,dt,cv=1e-7,length=.1,end=3600):
    dz=length/n;u=np.ones(n);r=cv*dt/dz**2
    A=np.zeros((3,n));A[1]=1+2*r;A[1,0]=1+3*r;A[1,-1]=1+r;A[0,1:]=-r;A[2,:-1]=-r
    for _ in range(round(end/dt)):u=solve_banded((1,1),A,u)
    U=1-u.mean();ref=float(average_degree(end,cv,length));return dict(cells=n,dt_s=dt,degree=U,reference=ref,error=U-ref,settlement_mm=length*.01*U*1000)
def settlement_audit(path):
    df=pd.read_csv(path/'eligible_stages.csv');rows=[]
    for tid,g in df.groupby('test_id'):
        g=g.sort_values('sigma_v');p=g.sigma_v.to_numpy();y=g.strain.to_numpy()
        if len(p)<3 or np.any(p<=0) or len(set(p[:-1]))<2:continue
        a,b=fit_stage('log',p[:-1],y[:-1]);pred=a+b*np.log(p[-1]/50);inc=b*np.log(p[-1]/p[-2]);rows.append(dict(test_id=tid,source_id=g.source_id.iloc[0],p_train_max_kpa=p[-2],p_test_kpa=p[-1],intercept_pct=a,log_slope_pct=b,observed_total_pct=y[-1],predicted_total_pct=pred,error_pp=pred-y[-1],observed_increment_pp=y[-1]-y[-2],predicted_increment_pp=inc,increment_error_pp=inc-(y[-1]-y[-2])))
    paired=pd.read_csv(path/'match_stage_pairs.csv');return pd.DataFrame(rows),dict(d003_matched_tests=int(paired.test_id.nunique()),d003_matched_stages=len(paired),d003_max_abs_delta_pp=float(paired.delta_pp.abs().max()),note='Matched D003 records are corroboration, not independent validation.')
def main(out,workers):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);rows=[];profiles=[];traces=[]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for r,p,t in ex.map(trial,CASES):rows.append(r);profiles.extend(p);traces.extend(t);print(r,flush=True)
    d=pd.DataFrame(rows);d.to_csv(out/'mechanical_scores.csv',index=False);pd.DataFrame(profiles).to_csv(out/'mechanical_profiles.csv',index=False);pd.DataFrame(traces).to_csv(out/'mechanical_trace.csv',index=False)
    cc=pd.DataFrame([consolidation_case(n,dt) for n,dt in [(20,60),(40,30),(80,15),(160,7.5)]]);cc.to_csv(out/'consolidation_scores.csv',index=False)
    archive=Path(__file__).resolve().parents[1]/'results/v040';ss,meta=settlement_audit(archive);ss.to_csv(out/'thaw_law_holdout.csv',index=False)
    meta.update(specimens=len(ss),median_abs_error_pp=float(ss.error_pp.abs().median()),mean_abs_error_pp=float(ss.error_pp.abs().mean()),median_increment_abs_error_pp=float(ss.increment_error_pp.abs().median()),source_equal_mae_pp=float(ss.groupby('source_id').error_pp.apply(lambda s:s.abs().mean()).mean()),archived_input_sha256=hashlib.sha256((archive/'eligible_stages.csv').read_bytes()).hexdigest())
    summary=dict(cases=len(d),successful=int(d.status.eq('ok').sum()),profiles=len(profiles),trace=len(traces),max_water_residual_m=float(d.water_residual_m.abs().max()),max_energy_residual_J_m2=float(d.energy_residual_J_m2.abs().max()),max_stress_error_pa=float(d.max_stress_error_pa.max()),settlement=meta);(out/'summary_v090.json').write_text(json.dumps(summary,indent=2));print(summary,flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--out',required=True);a.add_argument('--workers',type=int,default=4);v=a.parse_args();main(v.out,v.workers)
