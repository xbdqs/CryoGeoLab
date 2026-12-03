"""Independent figures for v0.8.5; gracefully skip absent completed cases."""
import argparse
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def main(results):
    root=Path(results);out=root/'figures';out.mkdir(exist_ok=True)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'svg.fonttype':'none','axes.spines.top':True,'axes.spines.right':True})
    def save(fig,name):
        fig.tight_layout()
        for ext in ('png','svg'):fig.savefig(out/f'{name}.{ext}',dpi=220,bbox_inches='tight')
        plt.close(fig)
    def read(name):
        try:return pd.read_csv(root/f'{name}.csv')
        except (FileNotFoundError,pd.errors.EmptyDataError):return pd.DataFrame()
    a=read('attempt_trace');p=read('adaptive_profiles');m=read('moving_mms');c=read('profile_comparison');s=read('snapshots')
    if not a.empty:
        fig,ax=plt.subplots(figsize=(6.2,3.8))
        for name,x in a[(a['mode']=='adaptive')&a.accepted].groupby('case'):
            ax.semilogy(x.time_end_s/60,x.dt_s,label=name)
        ax.set(xlabel='Elapsed time (min)',ylabel='Accepted trial interval (s)');ax.legend(fontsize=9);save(fig,'Fig01_step_sizes')
        fig,ax=plt.subplots(figsize=(6.2,3.8))
        x=a[a.case=='adaptive80'];y=x[x.accepted];z=x[~x.accepted]
        ax.scatter(y.time_start_s/60,y.error_ratio,s=12,label='Accepted');ax.scatter(z.time_start_s/60,z.error_ratio,s=16,marker='x',label='Rejected');ax.axhline(1,color='0.3',ls='--');ax.set(xlabel='Trial start (min)',ylabel='Normalized local error',yscale='log');ax.legend();save(fig,'Fig02_error_control')
    if not p.empty:
        for var,label in [('w','Total water (m³/m³)'),('ice','Ice water equivalent (m³/m³)'),('T','Temperature (°C)')]:
            fig,ax=plt.subplots(figsize=(5.6,4.3))
            for name,x in p[(p.time_s==1800)&(p['mode']=='adaptive')&(p.level==1)].groupby('case'):
                ax.plot(x[var],x.z*100,label=name)
            ax.invert_yaxis();ax.set(xlabel=label,ylabel='Depth (cm)');ax.legend();save(fig,f'Fig03_profile_{var}')
    if not c.empty:
        x=c[(c.time_s==1800)&(c.coarse_cells!=c.fine_cells)]
        if not x.empty:
            fig,ax=plt.subplots(figsize=(5.7,3.8));labels=[f'{a}–{b}' for a,b in zip(x.coarse_cells,x.fine_cells)];ax.plot(labels,x.w_rmse,'o-',label='Total water');ax.plot(labels,x.ice_rmse,'s-',label='Ice');ax.set(xlabel='Grid refinement',ylabel='Profile RMSE (m³/m³)');ax.legend();save(fig,'Fig04_spatial_refinement')
        x=c[(c.time_s==1800)&(c.fine=='reference80')]
        if not x.empty:
            fig,ax=plt.subplots(figsize=(5.7,3.8));ax.bar(x.coarse,x.w_rmse);ax.set(ylabel='Water RMSE vs 5 s comparator (m³/m³)');ax.tick_params(axis='x',rotation=15);save(fig,'Fig05_temporal_comparison')
    if not m.empty:
        x=m[(m.status=='ok')&(m.cells*m.dt_s==2400)].sort_values('cells')
        for k,label in [('water_rmse','Total water RMSE (m³/m³)'),('ice_rmse','Ice RMSE (m³/m³)'),('temperature_rmse','Temperature RMSE (°C)')]:
            if x.empty:continue
            fig,ax=plt.subplots(figsize=(5.5,3.7));ax.loglog(x.cells,x[k],'o-');ax.set_xticks(x.cells,labels=[str(v) for v in x.cells]);ax.set(xlabel='Cells',ylabel=label);save(fig,'Fig06_mms_'+k)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--results',required=True);main(a.parse_args().results)
