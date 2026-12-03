"""Separate closed freeze-thaw experiment, no permanent collapse law implied."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from .dynamic_benchmark import setup
from .mechanical1d import MechanicalColumn,MechanicalLaw
from .mechanical_adaptive import integrate,MechanicalControl
from .open1d import OpenBoundary
from .thaw_law import ThawCompressionLaw

def main(out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);s=setup('dynamic');n=20;length=.04;h0=np.full(n,float(s.from_water(.25)));t0=np.full(n,2.);c=MechanicalColumn(length,n,s,MechanicalLaw(),h0,gravity=False);ctl=MechanicalControl(min_dt=.001)
    h,t=h0.copy(),t0.copy();initial=c.soil.state(h,t);_,edge0=c.geometry(initial);records=[];profiles=[];offset=0.;budgets=[]
    for mode,temperature,end in [('freeze',-3.,1800.),('thaw',2.,3600.)]:
        status,p,tr,bud=integrate(c,h,t,end,(OpenBoundary(temperature),OpenBoundary(2)),ctl,checkpoints=(300,900,1800));budgets+=bud
        for ti,h,t in p:
            a=c.soil.state(h,t);z,ed=c.geometry(a);records.append(dict(phase=mode,time_s=offset+ti,height_change_mm=1000*(ed[-1]-edge0[-1]),ice_mm=1000*a['I'].sum()*c.dz,max_abs_strain=abs(a['e']).max(),min_temperature_C=t.min(),water_mm=1000*a['W'].sum()*c.dz))
            profiles.extend(dict(phase=mode,time_s=offset+ti,X_m=x,z_m=zz,T_C=tt,strain=e,W_ref=w,ice_ref=i) for x,zz,tt,e,w,i in zip(c.z,z,t,a['e'],a['W'],a['I']))
        if status['status']!='ok':raise RuntimeError(status)
        offset+=end
    pd.DataFrame(records).to_csv(out/'cycle_scores.csv',index=False);pd.DataFrame(profiles).to_csv(out/'cycle_profiles.csv',index=False)
    a=c.soil.state(h,t);sums={k:sum(d[k] for d in budgets) for k in ('water_change_m','water_boundary_m','energy_change_J_m2','energy_boundary_J_m2')}
    summary=dict(**sums,water_residual_m=sums['water_change_m']-sums['water_boundary_m'],energy_residual_J_m2=sums['energy_change_J_m2']-sums['energy_boundary_J_m2'],final_ice_mm=float(a['I'].sum()*c.dz*1000),final_height_change_mm=records[-1]['height_change_mm']);(out/'cycle_summary.json').write_text(json.dumps(summary,indent=2));print(summary)
    # Independently exercise bounded constitutive interface against archived holdout.
    p=Path(__file__).resolve().parents[1]/'results/v040/eligible_stages.csv';df=pd.read_csv(p);r=[]
    for tid,g in df.groupby('test_id'):
        g=g.sort_values('sigma_v');x=g.sigma_v.to_numpy();y=g.strain.to_numpy()
        if len(x)<3 or np.any(x<=0) or len(set(x[:-1]))<2:continue
        law=ThawCompressionLaw.fit(x[:-1],y[:-1]);pred=float(law.strain_pct(x[-1],allow_extrapolation=True));inc=float(law.increment_pct(x[-2],x[-1],allow_extrapolation=True));r.append(dict(test_id=tid,pressure_kpa=x[-1],prediction_pct=pred,increment_pct=inc))
    pd.DataFrame(r).to_csv(out/'thaw_interface_check.csv',index=False)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);a=p.parse_args();main(a.out)
