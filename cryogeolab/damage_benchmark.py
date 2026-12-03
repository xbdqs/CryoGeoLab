"""Matched cyclic THM ablations and separate nonlocal fracture experiments."""
import argparse,json
from pathlib import Path
import numpy as np,pandas as pd
from .damage2d import DamageTHM,DamageLaw
from .bondfracture2d import BondNetwork
from .heat2d import Grid2D,Boundary,SIDES
from .hydrothermal2d import WaterBoundary
from .pressure1d import PressureSoil
from .thm2d import THMParameters

def cycle_case(args):
 name,n,side,law,load=args;g=Grid2D(.3,.2,n,n*2//3);x,z=g.mesh;inc=(x>.12)&(x<.21)&(z>.06)&(z<.14);soil=PressureSoil(ks=2e-6,impedance=5.)
 s=DamageTHM(g,soil,np.where(inc,5e6,15e6),params=THMParameters(),law=law,kx_factor=np.where(inc,.1,1.),kz_factor=np.where(inc,.2,1.),thermal_x=np.where(inc,.6,1.5),thermal_z=np.where(inc,.6,1.5),kink_aware=True)
 st=s.initialize(-1-z,.5);V=g.volume;w0,_,_,H0=s.storage(st);now=0.;bw=be=0.;rej=0;rows=[];fields=[];ledger=[];r=s.elastic(st)
 def save():
  w,l,i,H=s.storage(st);top=r['u'][s.mech.ids[-1],1];d=s.law.damage(s.exposure);e,k=s.law.factors(s.exposure)
  rows.append(dict(case=name,time_s=now,water_L_m=(w-w0).sum()*V*1000,ice_kg_m=i.sum()*V*1000,lens_g_m=st.lens.sum()*V*1e6,mean_heave_mm=top.mean()*1000,max_heave_mm=top.max()*1000,differential_mm=np.ptp(top)*1000,mean_damage=d.mean(),max_damage=d.max(),min_E_ratio=e.min(),max_K_ratio=k.max(),mean_exposure=s.exposure.mean(),water_residual_m2=(w-w0).sum()*V-bw,heat_residual_J_m=(H-H0).sum()*V-be,force_residual_N_m=r['free_residual'],rejected=rej))
  for j,k0 in np.ndindex(g.shape):fields.append(dict(case=name,time_s=now,x_m=x[j,k0],z_m=z[j,k0],T_C=st.T[j,k0],head_m=st.h[j,k0],water=w[j,k0],liquid=l[j,k0],ice=i[j,k0],lens=st.lens[j,k0],exposure=s.exposure[j,k0],damage=d[j,k0],damage_used=r.get('damage_used',np.zeros(g.shape))[j,k0],eigenstrain=r['free_eigenstrain'][j,k0],sigma_z_Pa=r['stress'][j,k0,1]))
 save()
 def advance(dt,freeze):
  nonlocal st,r,now,bw,be,rej
  top=.5-3*np.exp(-((g.x-.11)/.065)**2) if freeze else np.full(n,3.)
  water={'left':WaterBoundary('head',-.6-g.z,.5)} if side else {};heat={'top':Boundary('temperature',top),'bottom':Boundary('temperature',.5)}
  try:a,b,d=s.step(st,dt,water,heat,traction=(0.,-load))
  except RuntimeError as e:
   rej+=1
   if dt<=2:raise RuntimeError(f'{name} {now} {e}') from e
   advance(dt/2,freeze);advance(dt/2,freeze);return
  st,r=a,b;now+=dt;bw+=sum(d['water_'+k] for k in SIDES);be+=sum(d['heat_'+k] for k in SIDES);ledger.append(dict(case=name,time_s=now,dt_s=dt,**d))
 for target,freeze in [(3600,True),(10800,False),(14400,True),(21600,False)]:
  while now<target-1e-8:advance(min(180 if n==12 else 120,target-now),freeze)
  save()
 print(name,rows[-1],flush=True);return rows,fields,ledger

def fracture_case(name,n,notch):
 pts=np.column_stack([a.ravel() for a in np.meshgrid(np.linspace(0,1,n),np.linspace(0,1,n))]);net=BondNetwork(pts,2.1/(n-1),E=1e7,critical=.002)
 if notch:net.notch(.5+0.25/(n-1),.35)
 left=np.flatnonzero(pts[:,0]==0);right=np.flatnonzero(pts[:,0]==1)
 def fixed(e):return {**{int(2*i):0. for i in left},**{int(2*i):e for i in right},int(2*left[0]+1):0.}
 prev=net.equilibrium(fixed(0));old=0.;work=release=0.;rows=[];fields=[];fail=None
 for e in np.r_[np.linspace(0,.003,31),.001,0.]:
  try:
   pre=net.equilibrium(fixed(e));delta=e-old;dw=.5*delta*(prev['force'][2*right].sum()+pre['force'][2*right].sum());r=net.advance(fixed(e),max_break=1)
  except RuntimeError as exc:fail=dict(case=name,strain=float(e),reason=str(exc));break
  work+=dw;release+=r['released'];old=e;prev=r
  rows.append(dict(case=name,step=len(rows),strain=e,reaction_N_m=r['force'][2*right].sum(),new_broken=r['broken'],broken_total=int((net.initial&~net.active).sum()),initial_notch_bonds=int((~net.initial).sum()),total_bonds=len(net.active),energy_J_m=r['energy'],work_J_m=work,released_J_m=release,energy_residual_J_m=work-release-r['energy'],free_residual_N_m=r['free_residual'],max_active_stretch=np.max(r['stretch'][net.active],initial=0.)))
  for (x,z),(ux,uz),d in zip(pts,r['u'],net.damage()):fields.append(dict(case=name,step=len(rows)-1,strain=e,x_m=x,z_m=z,ux_m=ux,uz_m=uz,bond_damage=d))
 # Save actual final bond graph, including pre-existing notch distinction.
 bonds=[dict(case=name,x1=pts[i,0],z1=pts[i,1],x2=pts[j,0],z2=pts[j,1],initial=bool(a),active=bool(b)) for i,j,a,b in zip(net.i,net.j,net.initial,net.active)]
 print(name,rows[-1],fail,flush=True);return rows,fields,bonds,fail

def run(out,workers):
 out=Path(out);out.mkdir(parents=True,exist_ok=True);law=DamageLaw();args=[('open_damage',12,True,law,0),('open_no_damage',12,True,DamageLaw(rate=0),0),('closed_damage',12,False,law,0),('loaded_damage',12,True,law,10000),('loaded_stress_inhibition',12,True,DamageLaw(stress_scale=10000),10000),('fine_damage',18,True,law,0)]
 from concurrent.futures import ProcessPoolExecutor
 if workers==1:rr=list(map(cycle_case,args))
 else:
  with ProcessPoolExecutor(max_workers=min(workers,len(args))) as pool:rr=list(pool.map(cycle_case,args))
 for k,name in enumerate(('cycles','fields','ledger')):pd.DataFrame([v for r in rr for v in r[k]]).to_csv(out/(name+'.csv'),index=False)
 ff=[fracture_case('intact_11',11,False),fracture_case('notched_11',11,True),fracture_case('notched_17',17,True)]
 for k,name in enumerate(('fracture','fracture_fields','bonds')):pd.DataFrame([v for r in ff for v in r[k]]).to_csv(out/(name+'.csv'),index=False)
 pd.DataFrame([r[3] for r in ff if r[3]],columns=['case','strain','reason']).to_csv(out/'fracture_failures.csv',index=False)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--workers',type=int,default=4);a=p.parse_args();run(a.out,a.workers)
