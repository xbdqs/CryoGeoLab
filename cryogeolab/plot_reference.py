"""Independent PNG/SVG panels; no observational validation implied."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

def main(results,out):
    results=Path(results);out=Path(out);out.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':True,'axes.spines.right':True,'savefig.dpi':300})
    def save(fig,name):
        for ext in ('png','svg'):fig.savefig(out/f'{name}.{ext}',bbox_inches='tight')
        plt.close(fig)
    r=pd.read_csv(results/'local_flux_reference.csv');r=r[(r.status=='ok')&(r.group!='controlled')];r=r.assign(regime=np.where((r.t0<0)&(r.t1<0),'Frozen','Unfrozen'))
    cols=['harmonic','geometric','split_path','kirchhoff','series'];labels=['Harmonic','Geometric','Split path','Kirchhoff','Series']
    for regime in ('Frozen','Unfrozen'):
        g=r[r.regime==regime];fig,ax=plt.subplots(figsize=(6.5,3.6));data=[np.maximum(g[c+'_relative_error'].to_numpy()*100,1e-8) for c in cols];ax.boxplot(data,showfliers=True);ax.set_xticks(range(1,len(labels)+1),labels=labels);ax.set_yscale('log');ax.set_ylabel('Absolute relative flux error (%)');ax.set_title(f'{regime} archived faces (n={len(g)})');ax.tick_params(axis='x',rotation=15);save(fig,'Fig01_flux_'+regime.lower())
    m=pd.read_csv(results/'manufactured_scores.csv');m=m[((m.cells==20)&(m.dt_s==120))|((m.cells==40)&(m.dt_s==60))|((m.cells==80)&(m.dt_s==30))]
    for col,label in [('water_rmse','Total water RMSE (m³/m³)'),('temperature_rmse','Temperature RMSE (°C)')]:
        fig,ax=plt.subplots(figsize=(5.7,3.7));
        for name,g in m.groupby('regime'):g=g.sort_values('cells');ax.loglog(g.cells,g[col],marker='o',label=name.capitalize())
        ax.set_xticks([20,40,80],labels=['20','40','80']);ax.set_xlabel('Cells (time step 120, 60, 30 s)');ax.set_ylabel(label);ax.legend(frameon=False);save(fig,'Fig02_mms_'+col)
    d=pd.read_csv(results/'condition_profiles.csv');d=d[d.cells==320];fig,ax=plt.subplots(figsize=(5.7,3.8))
    for name,g in d.groupby('scheme'):ax.semilogx(g.liquid_to_total_sensitivity,g.z*1000,label=name.replace('_',' '))
    ax.invert_yaxis();ax.set_xlabel('Fixed-temperature liquid-to-total water sensitivity');ax.set_ylabel('Depth (mm)');ax.legend(frameon=False);save(fig,'Fig03_sensitivity')
    d=pd.read_csv(results/'condition_summary.csv');fig,ax=plt.subplots(figsize=(5.5,3.8));
    for name,g in d.groupby('scheme'):ax.semilogy(g.cells,g.condition_2,marker='o',label=name.replace('_',' '))
    ax.set_xlabel('Cells');ax.set_ylabel('Scaled residual Jacobian condition number');ax.legend(frameon=False);save(fig,'Fig04_condition')
    if (results/'replay_comparison.csv').exists() and len(pd.read_csv(results/'replay_comparison.csv')):
        d=pd.read_csv(results/'replay_comparison.csv');fig,ax=plt.subplots(figsize=(5.7,3.7))
        for name,g in d.groupby('comparison'):ax.plot(g.time_s/3600,g.w_max_abs,marker='o',label=name.replace('_',' '))
        ax.set_xlabel('Elapsed time (h)');ax.set_ylabel('Maximum total water difference (m³/m³)');ax.legend(frameon=False,fontsize=8);save(fig,'Fig05_replay')
    if (results/'adaptive_trace.csv').exists() or (results/'fixed_trace.csv').exists():
        try: d=pd.read_csv(results/'adaptive_trace.csv' if (results/'adaptive_trace.csv').exists() else results/'fixed_trace.csv')
        except pd.errors.EmptyDataError: d=pd.DataFrame()
        if not d.empty:
            fig,ax=plt.subplots(figsize=(5.7,3.7));ax.semilogy(d.time_s/3600,np.maximum(abs(d.cold_boundary_flux_m_s),1e-30));ax.set_xlabel('Elapsed time (h)');ax.set_ylabel('Absolute first interior face flux (m/s)');save(fig,'Fig06_cold_face_flux')
        else: print('Fig06 skipped: no accepted replay step')
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--results',required=True);a.add_argument('--out',required=True);v=a.parse_args();main(v.results,v.out)
