"""Compare independent benchmark extensions with archived reference data; plots per figure."""
import argparse,json
from pathlib import Path
import pandas as pd,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def report(out,root):
 out=Path(out);root=Path(root);figs=out/'figures';figs.mkdir(exist_ok=True);b=out/'benchmark';e=out/'engineering';scores=pd.read_csv(b/'scores.csv');metrics=pd.read_csv(b/'metrics.csv');ledger=pd.read_csv(b/'ledger.csv');old=pd.read_csv(root/'v09432/combined_scores.csv');ref=pd.read_csv(root/'v09431/ensemble_timeseries.csv');thresholds=pd.read_csv(root/'v09431/threshold_comparison.csv');r=thresholds[(thresholds.model.str.startswith('Model'))&(thresholds.status=='crossed')];comp=[];thr=[];aud=[]
 def save(fig,name):fig.tight_layout();fig.savefig(figs/(name+'.png'),dpi=180);fig.savefig(figs/(name+'.svg'));plt.close(fig)
 for c in scores.itertuples():
  ts=r[(r.protocol==c.protocol)&np.isclose(r.gradient,c.gradient)].threshold_s/3600;v=c.threshold_s/3600;thr.append(dict(case=c.case,protocol=c.protocol,gradient=c.gradient,threshold_h=v,reference_n=len(ts),ref_min_h=ts.min(),ref_median_h=ts.median(),ref_max_h=ts.max(),status='crossed' if np.isfinite(v) else 'not_crossed_by_end',within_reference=bool(ts.min()<=v<=ts.max())))
  gm=metrics[metrics.case==c.case];base=ref[(ref.protocol==c.protocol)&np.isclose(ref.gradient,c.gradient)&ref.case.str.contains('36x12' if c.protocol=='TH2' else '24x24')]
  for metric,a in base.groupby('metric'):
   a=a[(a.time_s>0)&(a.time_s<=(43200 if c.protocol=='TH2' else 86400))&(a.n_models>=3)&a.time_s.between(gm.time_s.min(),gm.time_s.max())].drop_duplicates('time_s').sort_values('time_s');y=np.interp(a.time_s,gm.time_s,gm[metric]);v=a['median'].to_numpy()
   if not len(a):continue
   comp.append(dict(case=c.case,metric=metric,n=len(a),rmse=np.sqrt(np.mean((y-v)**2)),bias=np.mean(y-v),fraction_in_range=np.mean((y>=a['min'])&(y<=a['max']))))
   if metric not in ('Tmin_C','keq_m_s'):continue
   fig,ax=plt.subplots(figsize=(6.6,4));x=a.time_s/3600;ax.fill_between(x,a['min'],a['max'],alpha=.2,label='Reference range');ax.plot(x,v,'--',label='Reference median');ax.plot(x,y,label='Conservative solver');ax.set(xlabel='Time (h)',ylabel='Minimum temperature (°C)' if metric=='Tmin_C' else 'Equivalent conductivity (m/s)',title=f'{c.protocol}, {100*c.gradient:g}%, {c.nx}×{c.nz}');ax.legend(frameon=False);ax.set_yscale('log' if metric=='keq_m_s' else 'linear');save(fig,c.case)
  l=ledger[ledger.case==c.case];w=l.water_increment_m3-l.water_in_m3;h=l.heat_increment_J-l.heat_in_J;aud.append(dict(case=c.case,steps=len(l),max_water_m3=w.abs().max(),cumulative_water_m3=w.cumsum().abs().max(),max_energy_J=h.abs().max(),cumulative_energy_J=h.cumsum().abs().max(),max_normalized_residual=l.max_residual.max()))
 for name,rows in [('ensemble_scores',comp),('thresholds',thr),('audit',aud)]:pd.DataFrame(rows).to_csv(out/(name+'.csv'),index=False)
 # matched same grid and physics, nominal dt only differs; previous threshold and current.
 joined=pd.concat([old,scores],ignore_index=True);g=joined[(joined.protocol=='TH2')&np.isclose(joined.gradient,.09)&(joined.nx==54)&(joined.nz==18)].sort_values('dt_s');g[['case','dt_s','threshold_s','steps','rejected']].to_csv(out/'fixed_grid_time_check.csv',index=False)
 d=pd.read_csv(e/'metrics.csv');f=pd.read_csv(e/'fields.csv');n=pd.read_csv(e/'nodes.csv');
 for metric,label in [('water_change_L_m','Net water uptake (L/m)'),('ice_kg_m','Ice mass equivalent (kg/m)'),('differential_heave_mm','Differential vertical displacement (mm)')]:
  fig,ax=plt.subplots(figsize=(6.6,4));
  for name,a in d.groupby('case'):ax.plot(a.time_s/3600,a[metric],marker='o',label=name.replace('_',' '))
  ax.set(xlabel='Time (h)',ylabel=label);ax.legend(frameon=False);save(fig,'engineering_'+metric)
 a=f[(f.case=='side_supply_fine')&(f.time_s==7200)];u=n[(n.case=='side_supply_fine')&(n.time_s==7200)];
 for metric,label in [('T_C','Temperature (°C)'),('ice','Ice water equivalent (m³/m³)'),('sigma_z_Pa','Vertical stress (kPa)')]:
  v=a.pivot(index='z_m',columns='x_m',values=metric);fig,ax=plt.subplots(figsize=(6.6,4));im=ax.imshow(v.to_numpy()/(1000 if metric=='sigma_z_Pa' else 1),origin='lower',extent=(0,.6,0,.4),aspect='equal');fig.colorbar(im,ax=ax,label=label);ax.set(xlabel='x (m)',ylabel='z (m)');save(fig,'engineering_'+metric)
 v=u.pivot(index='z_m',columns='x_m',values='uz_m');fig,ax=plt.subplots(figsize=(6.6,4));im=ax.imshow(v.to_numpy()*1000,origin='lower',extent=(0,.6,0,.4),aspect='equal');fig.colorbar(im,ax=ax,label='Vertical displacement (mm)');ax.set(xlabel='x (m)',ylabel='z (m)');save(fig,'engineering_displacement')
 summary=dict(benchmark=json.loads((b/'summary.json').read_text()),engineering=json.loads((e/'summary.json').read_text()),ensemble_rows=len(comp),max_benchmark_normalized_residual=float(pd.DataFrame(aud).max_normalized_residual.max()),figures=len(list(figs.glob('*.png'))));(out/'summary.json').write_text(json.dumps(summary,indent=2));print(summary)
 if not scores.completed.all() or summary['max_benchmark_normalized_residual']>2e-9 or summary['engineering']['max_mass_residual_m2']>1e-9 or summary['engineering']['max_heat_residual_J_m']>1e-2 or summary['engineering']['max_force_residual_N_m']>1e-6:raise RuntimeError('audit failed')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--root',default='results');a=p.parse_args();report(a.out,a.root)
