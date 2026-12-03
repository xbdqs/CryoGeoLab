"""Synthetic asymmetric freezing with optional side supply and one-way elasticity.
All material values illustrative; pore-ice expansion proxy only, no frost lens or thaw collapse.
"""
import argparse,json
from pathlib import Path
import numpy as np,pandas as pd
from .heat2d import Grid2D,Boundary
from .hydrothermal2d import Hydrothermal2D,WaterBoundary
from .pressure1d import PressureSoil
from .mechanical2d import Elastic2D

def run(out):
 out=Path(out);out.mkdir(parents=True,exist_ok=True); metrics=[];fields=[];nodes=[];ledger=[]
 for name,side,n in [('closed',False,24),('side_supply',True,24),('side_supply_fine',True,36)]:
  g=Grid2D(.6,.4,n,n*2//3);x,z=g.mesh;inc=(x>.24)&(x<.42)&(z>.12)&(z<.28);soil=PressureSoil(ks=2e-6,impedance=5.);s=Hydrothermal2D(g,soil,kx_factor=np.where(inc,.1,1.),kz_factor=np.where(inc,.2,1.),thermal_x=np.where(inc,.6,1.5),thermal_z=np.where(inc,.6,1.5),kink_aware=True)
  m=Elastic2D(g,np.where(inc,5e6,15e6),.3);h=-1-z;t=np.full(g.shape,.5);w0,_,_,_,_,H0=soil.pressure_state(h,t);W0=w0.sum()*g.volume;E0=H0.sum()*g.volume;now=0.;bw=be=0.;steps=rej=0
  def save():
   w,l,i,_,_,H=soil.pressure_state(h,t);e=i*(1000/920-1)/3 # isotropic free volumetric expansion proxy, not measured heave
   r=m.solve(e);u=r['u'];top=u[m.ids[-1],1];st=r['stress'];metrics.append(dict(case=name,time_s=now,water_change_L_m=(w.sum()*g.volume-W0)*1000,ice_kg_m=i.sum()*g.volume*1000,Tmin_C=t.min(),max_heave_mm=top.max()*1000,min_heave_mm=top.min()*1000,differential_heave_mm=np.ptp(top)*1000,max_abs_stress_kPa=np.abs(st).max()/1000,elastic_energy_J_m=r['energy_J_m'],free_force_residual_N_m=r['free_residual'],global_force_residual_N_m=np.max(abs(r['force_balance'])),water_residual_m2=w.sum()*g.volume-W0-bw,energy_residual_J_m=H.sum()*g.volume-E0-be,accepted=steps,rejected=rej))
   for j,k in np.ndindex(g.shape):fields.append(dict(case=name,time_s=now,x_m=x[j,k],z_m=z[j,k],T_C=t[j,k],head_m=h[j,k],water=w[j,k],ice=i[j,k],eigenstrain=e[j,k],sigma_x_Pa=st[j,k,0],sigma_z_Pa=st[j,k,1],tau_xz_Pa=st[j,k,2]))
   for (xx,zz),(ux,uz) in zip(m.nodes,u):nodes.append(dict(case=name,time_s=now,x_m=xx,z_m=zz,ux_m=ux,uz_m=uz))
  save();dt=120 if n==24 else 80
  def advance(step):
   nonlocal h,t,now,bw,be,steps,rej
   when=now+step;top=.5-4*np.exp(-((g.x-.22)/.12)**2) if when<=7200 else np.full(n,2.)
   water={'left':WaterBoundary('head',-.6-g.z,.5)} if side else {};heat={'top':Boundary('temperature',top),'bottom':Boundary('temperature',.5)}
   try:a,b,d=s.step(h,t,step,water,heat)
   except RuntimeError:
    rej+=1
    if step<2:raise
    advance(step/2);advance(step/2);return
   h,t=a,b;now+=step;steps+=1;bw+=sum(d['water_'+k] for k in ('left','right','top','bottom'));be+=sum(d['heat_'+k] for k in ('left','right','top','bottom'));ledger.append(dict(case=name,time_s=now,dt_s=step,**d))
  for target in (3600,7200,10800,14400):
   while now<target-1e-8:advance(min(dt,target-now))
   save()
  print(name,metrics[-1],flush=True)
 for f,r in [('metrics',metrics),('fields',fields),('nodes',nodes),('ledger',ledger)]:pd.DataFrame(r).to_csv(out/(f+'.csv'),index=False)
 d=pd.DataFrame(metrics);l=pd.DataFrame(ledger);summary=dict(cases=d.case.nunique(),accepted=len(l),rejected=int(d.groupby('case').rejected.max().sum()),max_mass_residual_m2=float(d.water_residual_m2.abs().max()),max_heat_residual_J_m=float(d.energy_residual_J_m.abs().max()),max_force_residual_N_m=float(d.free_force_residual_N_m.max()));(out/'summary.json').write_text(json.dumps(summary,indent=2));print(summary)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--out',required=True);run(p.parse_args().out)
