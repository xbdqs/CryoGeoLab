"""Controlled 2-D freeze-thaw THM cases with matched ablations."""
import argparse,json
from pathlib import Path
from dataclasses import replace
import numpy as np,pandas as pd
from .thm2d import THM2D,THMParameters
from .heat2d import Grid2D,Boundary,SIDES
from .hydrothermal2d import WaterBoundary
from .pressure1d import PressureSoil

def run_case(name,n,side,p):
 g=Grid2D(.3,.2,n,n*2//3);x,z=g.mesh;inc=(x>.12)&(x<.21)&(z>.06)&(z<.14);soil=PressureSoil(ks=2e-6,impedance=5.)
 s=THM2D(g,soil,np.where(inc,5e6,15e6),params=p,kx_factor=np.where(inc,.1,1.),kz_factor=np.where(inc,.2,1.),thermal_x=np.where(inc,.6,1.5),thermal_z=np.where(inc,.6,1.5),kink_aware=True)
 st=s.initialize(-1-z,np.full(g.shape,.5));w0,_,_,H0=s.storage(st);V=g.volume;now=0.;bw=be=0.;steps=rej=0;metrics=[];fields=[];nodes=[];ledger=[];r=s.elastic(st)
 def save():
  w,l,i,H=s.storage(st);u=r['u'];top=u[s.mech.ids[-1],1];stress=r['stress'];eff=r['effective_stress']
  metrics.append(dict(case=name,time_s=now,water_change_L_m=(w-w0).sum()*V*1000,ice_matrix_kg_m=i.sum()*V*1000,lens_kg_m=st.lens.sum()*V*1000,collapse_area_m2=st.collapse.sum()*V,Tmin_C=st.T.min(),max_heave_mm=top.max()*1000,min_heave_mm=top.min()*1000,mean_heave_mm=top.mean()*1000,differential_heave_mm=np.ptp(top)*1000,stress_kPa=np.abs(stress).max()/1000,pore_term_kPa=np.abs(r['pore_term_Pa']).max()/1000,scale_min=s.scale(st.ev,st.lens).min(),scale_max=s.scale(st.ev,st.lens).max(),water_residual_m2=(w-w0).sum()*V-bw,heat_residual_J_m=(H-H0).sum()*V-be,force_residual_N_m=r['free_residual'],accepted=steps,rejected=rej))
  for j,k in np.ndindex(g.shape):fields.append(dict(case=name,time_s=now,x_m=x[j,k],z_m=z[j,k],head_m=st.h[j,k],T_C=st.T[j,k],water=w[j,k],liquid=l[j,k],matrix_ice=i[j,k],lens=st.lens[j,k],collapse=st.collapse[j,k],ev=st.ev[j,k],sigma_z_Pa=stress[j,k,1],effective_sigma_z_Pa=eff[j,k,1],pore_term_Pa=r['pore_term_Pa'][j,k]))
  for (xx,zz),(ux,uz) in zip(s.mech.nodes,u):nodes.append(dict(case=name,time_s=now,x_m=xx,z_m=zz,ux_m=ux,uz_m=uz))
 save()
 def advance(dt):
  nonlocal st,r,now,bw,be,steps,rej
  when=now+dt;top=.5-3*np.exp(-((g.x-.11)/.065)**2) if when<=3600 else np.full(n,3.)
  water={'left':WaterBoundary('head',-.6-g.z,.5)} if side else {};heat={'top':Boundary('temperature',top),'bottom':Boundary('temperature',.5)}
  try:a,b,d=s.step(st,dt,water,heat)
  except RuntimeError as e:
   rej+=1
   if dt<2:raise RuntimeError(f'{name} at {now}: {e}') from e
   advance(dt/2);advance(dt/2);return
  st,r=a,b;now+=dt;steps+=1;bw+=sum(d['water_'+k] for k in SIDES);be+=sum(d['heat_'+k] for k in SIDES);ledger.append(dict(case=name,time_s=now,dt_s=dt,**d))
 for target in (1800,3600,5400,7200,10800):
  while now<target-1e-8:advance(min(180 if n==12 else 120,target-now))
  save()
 print(name,metrics[-1],flush=True);return metrics,fields,nodes,ledger

def run(out,workers=1):
 out=Path(out);out.mkdir(parents=True,exist_ok=True);p=THMParameters();rows=[[],[],[],[]]
 cases=[('closed',12,False,p),('open',12,True,p),('no_feedback',12,True,replace(p,feedback=False)),('no_lens',12,True,replace(p,growth=0)),('no_collapse',12,True,replace(p,collapse_fraction=0)),('fine',18,True,p)]
 if workers<1:raise ValueError("workers must be positive")
 if workers==1:
  results=[run_case(*a) for a in cases]
 else:
  from concurrent.futures import ProcessPoolExecutor
  with ProcessPoolExecutor(max_workers=min(workers,len(cases))) as pool:
   results=list(pool.map(_run_args,cases))
 for result in results:
  for r,v in zip(rows,result):r.extend(v)
 for name,r in zip(('metrics','fields','nodes','ledger'),rows):pd.DataFrame(r).to_csv(out/(name+'.csv'),index=False)
 m=pd.DataFrame(rows[0]);l=pd.DataFrame(rows[3]);summary=dict(cases=len(cases),accepted=len(l),rejected=int(m.groupby('case').rejected.max().sum()),max_water_residual_m2=float(m.water_residual_m2.abs().max()),max_heat_residual_J_m=float(m.heat_residual_J_m.abs().max()),max_force_residual_N_m=float(m.force_residual_N_m.max()),max_coupling_residual=float(l.coupling_residual.max()),max_outer=int(l.outer.max()),max_inner_residual=float(l.max_residual.max()))
 (out/'summary.json').write_text(json.dumps(summary,indent=2));print(summary)
def _run_args(args):return run_case(*args)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--workers',type=int,default=1);a=p.parse_args();run(a.out,a.workers)
