"""Independent output-ledger audit, scalar warm compression reference, plots."""
import argparse,json
from pathlib import Path
import numpy as np,pandas as pd
from scipy.optimize import brentq
from .thm2d import THM2D,THMParameters,ICE_RATIO
from .pressure1d import PressureSoil
from .heat2d import Grid2D,SIDES

def load_reference():
 g=Grid2D(.12,.12,4,4);soil=PressureSoil();E=10e6;nu=.3;p=THMParameters(growth=0);s=THM2D(g,soil,E,nu,params=p,gravity=False);a=s.initialize(-1.,.5);w0=float(soil.storage(-1.));mu=E/(2*(1+nu));lam=E*nu/((1+nu)*(1-2*nu));out=[]
 for force in (10000.,20000.,0.):
  def ev(h):return (-force+2*p.biot*(float(soil.storage(h))/soil.saturated)*1000*9.80665*(h+1))/(2*(lam+mu))
  h=brentq(lambda h:(1+p.biot*ev(h)/soil.saturated)*float(soil.storage(h))-w0,-2.,-.1,xtol=1e-14)
  a,r,d=s.step(a,30,traction=(0.,-force));out.append(dict(load_Pa=force,reference_head_m=h,numeric_head_m=a.h.mean(),max_head_error_m=np.max(abs(a.h-h)),reference_ev=ev(h),max_ev_error=np.max(abs(a.ev-ev(h))),max_temperature_error_C=np.max(abs(a.T-.5)),water_residual_m2=d['water_residual'],force_residual_N_m=r['free_residual']))
 return pd.DataFrame(out)

def report(out):
 out=Path(out);m=pd.read_csv(out/'metrics.csv');f=pd.read_csv(out/'fields.csv');l=pd.read_csv(out/'ledger.csv');nodes=pd.read_csv(out/'nodes.csv');aud=[]
 for case,sub in m.groupby('case',sort=False):
  a=f[f.case==case];b=l[l.case==case];V=.3*.2/len(a[a.time_s==0]);initial=a[a.time_s==0];w0=initial.water.sum()*V;H0=(2e6*initial.T_C+1000*333700*initial.liquid).sum()*V
  for row in sub.itertuples():
   c=a[a.time_s==row.time_s];hist=b[b.time_s<=row.time_s+1e-8];bw=sum(hist['water_'+s].sum() for s in SIDES);be=sum(hist['heat_'+s].sum() for s in SIDES);w=c.water.sum()*V;H=(2e6*c.T_C+1000*333700*c.liquid).sum()*V
   aud.append(dict(case=case,time_s=row.time_s,phase_error=float(np.max(abs(c.water-c.liquid-c.matrix_ice-c.lens))),water_residual_m2=w-w0-bw,heat_residual_J_m=H-H0-be,water_ledger_diff_m2=w-w0-bw-row.water_residual_m2,heat_ledger_diff_J_m=H-H0-be-row.heat_residual_J_m,stress_identity_Pa=float(np.max(abs(c.effective_sigma_z_Pa-c.sigma_z_Pa-c.pore_term_Pa))),lens_min=c.lens.min(),collapse_min=c.collapse.min()))
 a=pd.DataFrame(aud);a.to_csv(out/'audit.csv',index=False);ref=load_reference();ref.to_csv(out/'load_reference.csv',index=False)
 # state chronology: snapshots only, ledger per accepted step
 collapse_monotone=all(np.min(np.diff(v.sort_values('time_s').collapse.to_numpy()),initial=0)>=-1e-12 for _,v in f.groupby(['case','x_m','z_m']))
 summary=dict(max_phase_error=float(a.phase_error.max()),max_water_residual_m2=float(a.water_residual_m2.abs().max()),max_heat_residual_J_m=float(a.heat_residual_J_m.abs().max()),max_water_ledger_diff_m2=float(a.water_ledger_diff_m2.abs().max()),max_heat_ledger_diff_J_m=float(a.heat_ledger_diff_J_m.abs().max()),max_stress_identity_Pa=float(a.stress_identity_Pa.max()),collapse_monotone=bool(collapse_monotone),max_load_head_error_m=float(ref.max_head_error_m.max()),max_load_ev_error=float(ref.max_ev_error.max()),max_load_temperature_error_C=float(ref.max_temperature_error_C.max()))
 assert summary['max_phase_error']<1e-12 and summary['max_water_residual_m2']<1e-10 and summary['max_heat_residual_J_m']<.01 and summary['max_stress_identity_Pa']<1e-8 and summary['max_load_head_error_m']<1e-5 and collapse_monotone and a.lens_min.min()>=0 and a.collapse_min.min()>=0
 (out/'audit_summary.json').write_text(json.dumps(summary,indent=2));print(summary)
 import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
 figs=out/'figures';figs.mkdir(exist_ok=True)
 def save(fig,name):
  for ext in ('png','svg'):fig.savefig(figs/(name+'.'+ext),dpi=180,bbox_inches='tight')
  plt.close(fig)
 for c,label in [('water_change_L_m','Net water uptake (L/m)'),('lens_kg_m','Segregated ice (kg/m)'),('mean_heave_mm','Mean surface displacement (mm)'),('differential_heave_mm','Differential surface displacement (mm)'),('collapse_area_m2','Integrated irreversible strain (m²)')]:
  fig,ax=plt.subplots(figsize=(6.4,4.2));
  for name,v in m.groupby('case',sort=False):ax.plot(v.time_s/60,v[c],'-o',ms=3,label=name)
  ax.set(xlabel='Time (min)',ylabel=label);ax.axvline(60,ls='--',lw=.8,color='gray');ax.legend(fontsize=8);save(fig,c)
 for key,label in [('T_C','Temperature (°C)'),('lens','Segregated ice (water equivalent)'),('collapse','Irreversible volumetric contraction'),('sigma_z_Pa','Vertical total stress (Pa)')]:
  v=f[(f.case=='fine')&(f.time_s==(10800 if key=='collapse' else 3600))];a=v.pivot(index='z_m',columns='x_m',values=key);fig,ax=plt.subplots(figsize=(6,4));im=ax.imshow(a,origin='lower',extent=[0,.3,0,.2],aspect='equal');fig.colorbar(im,ax=ax,label=label);ax.set(xlabel='x (m)',ylabel='z (m)');save(fig,'field_'+key)
 v=nodes[(nodes.case=='fine')&(nodes.time_s.isin([3600,10800]))];fig,ax=plt.subplots(figsize=(6,4));
 for time,s in v.groupby('time_s'):s=s[s.z_m==s.z_m.max()];ax.plot(s.x_m,s.uz_m*1000,label=f'{time/60:.0f} min')
 ax.set(xlabel='x (m)',ylabel='Surface vertical displacement (mm)');ax.legend();save(fig,'surface_displacement')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--out',required=True);report(p.parse_args().out)
