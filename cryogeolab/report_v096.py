"""Independent snapshot/ledger audit and plots of v0.9.6 candidate models."""
import argparse,json
from pathlib import Path
import pandas as pd,numpy as np
from .heat2d import SIDES

def report(out):
 out=Path(out);m=pd.read_csv(out/'cycles.csv');f=pd.read_csv(out/'fields.csv');l=pd.read_csv(out/'ledger.csv');b=pd.read_csv(out/'fracture.csv');bf=pd.read_csv(out/'fracture_fields.csv');edges=pd.read_csv(out/'bonds.csv');fails=pd.read_csv(out/'fracture_failures.csv');rows=[]
 for name,v in f.groupby('case'):
  a=v[v.time_s==0];V=.06/len(a);W0=a.water.sum()*V;H0=(2e6*a.T_C+333700000*a.liquid).sum()*V;lawrate=0 if name=='open_no_damage' else 6.
  for t,c in v.groupby('time_s'):
   hist=l[(l.case==name)&(l.time_s<=t+1e-8)];bw=sum(hist['water_'+s].sum() for s in SIDES);be=sum(hist['heat_'+s].sum() for s in SIDES)
   rows.append(dict(case=name,time_s=t,phase_error=np.max(abs(c.water-c.liquid-c.ice-c.lens)),water_residual_m2=c.water.sum()*V-W0-bw,heat_residual_J_m=(2e6*c.T_C+333700000*c.liquid).sum()*V-H0-be,damage_law_error=np.max(abs(c.damage-.8*(1-np.exp(-lawrate*c.exposure)))),exposure_ledger_error=c.exposure.sum()*V-hist.melt_exposure_increment.sum()))
 a=pd.DataFrame(rows);a.to_csv(out/'audit.csv',index=False)
 monotone=all(np.min(np.diff(v.sort_values('time_s').exposure),initial=0)>=-1e-13 for _,v in f.groupby(['case','x_m','z_m']));irrev=all(np.min(np.diff(v.sort_values('step').broken_total),initial=0)>=0 for _,v in b.groupby('case'))
 summary=dict(cycle_cases=int(m.case.nunique()),accepted=len(l),rejected=int(m.groupby('case').rejected.max().sum()),fracture_cases=int(b.case.nunique()),fracture_failures=len(fails),max_phase_error=float(a.phase_error.max()),max_water_residual_m2=float(a.water_residual_m2.abs().max()),max_heat_residual_J_m=float(a.heat_residual_J_m.abs().max()),max_damage_law_error=float(a.damage_law_error.max()),max_exposure_ledger_error=float(a.exposure_ledger_error.abs().max()),max_coupling_residual=float(l.coupling_residual.max()),max_thm_force_residual_N_m=float(m.force_residual_N_m.max()),max_fracture_force_residual_N_m=float(b.free_residual_N_m.max()),max_fracture_energy_residual_J_m=float(b.energy_residual_J_m.abs().max()),exposure_monotone=bool(monotone),fracture_irreversible=bool(irrev))
 (out/'summary.json').write_text(json.dumps(summary,indent=2));print(summary)
 assert monotone and irrev and summary['max_phase_error']<1e-12 and summary['max_water_residual_m2']<1e-10 and summary['max_heat_residual_J_m']<.02 and summary['max_damage_law_error']<1e-12 and summary['max_exposure_ledger_error']<1e-12 and summary['max_fracture_energy_residual_J_m']<1e-6 and summary['max_fracture_force_residual_N_m']<1e-5
 import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
 dest=out/'figures';dest.mkdir(exist_ok=True)
 def save(fig,name):
  for ext in ('png','svg'):fig.savefig(dest/(name+'.'+ext),dpi=180,bbox_inches='tight')
  plt.close(fig)
 for col,label in [('max_damage','Maximum damage'),('mean_heave_mm','Mean surface displacement (mm)'),('water_L_m','Net water uptake (L/m)'),('lens_g_m','Segregated ice (g/m)'),('min_E_ratio','Minimum elastic modulus ratio')]:
  fig,ax=plt.subplots(figsize=(6.8,4.4))
  for name,v in m.groupby('case',sort=False):ax.plot(v.time_s/3600,v[col],'-o',ms=3,label=name)
  for x in (1,3,4):ax.axvline(x,color='gray',lw=.7,ls='--')
  ax.set(xlabel='Time (h)',ylabel=label);ax.legend(fontsize=8);save(fig,col)
 for col,label in [('damage','Damage'),('exposure','Cumulative melted water equivalent'),('T_C','Temperature (°C)')]:
  v=f[(f.case=='fine_damage')&(f.time_s==21600)];fig,ax=plt.subplots(figsize=(6,4));im=ax.imshow(v.pivot(index='z_m',columns='x_m',values=col),origin='lower',extent=[0,.3,0,.2],aspect='equal');fig.colorbar(im,ax=ax,label=label);ax.set(xlabel='x (m)',ylabel='z (m)');save(fig,'field_'+col)
 for col,label in [('reaction_N_m','Horizontal reaction (N/m)'),('broken_total','New broken bonds'),('released_J_m','Cumulative released energy (J/m)')]:
  fig,ax=plt.subplots(figsize=(6.4,4.2))
  for name,v in b.groupby('case',sort=False):ax.plot(v.strain,v[col],'-o',ms=2,label=name)
  ax.set(xlabel='Applied strain',ylabel=label);ax.legend();save(fig,'fracture_'+col)
 for name,v in edges.groupby('case'):
  from matplotlib.collections import LineCollection
  fig,ax=plt.subplots(figsize=(5,5));
  for mask,color,label,lw in [(v.active,'#bbbbbb','intact',.4),(~v.initial,'#333333','initial notch',1.1),(v.initial&~v.active,'#b52d2d','new broken',1.3)]:
   e=v[mask];seg=np.stack([e[['x1','z1']].to_numpy(),e[['x2','z2']].to_numpy()],axis=1);ax.add_collection(LineCollection(seg,colors=color,linewidths=lw,label=label))
  ax.set(xlim=(-.02,1.02),ylim=(-.02,1.02),aspect='equal',xlabel='x (m)',ylabel='z (m)');ax.legend(fontsize=8);save(fig,'bonds_'+name)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--out',required=True);report(p.parse_args().out)
