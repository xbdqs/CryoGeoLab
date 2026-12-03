"""Independent figures from exported numerical tables."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def main(results,out):
    p=Path(results);o=Path(out);o.mkdir(parents=True,exist_ok=True);a=pd.read_csv(p/'pressure_scores.csv');b=pd.read_csv(p/'pressure_profiles.csv');tr=pd.read_csv(p/'saturated_transient.csv')
    plt.rcParams.update({'font.size':11,'axes.spines.top':True,'axes.spines.right':True,'figure.dpi':140,'savefig.dpi':300,'font.family':'DejaVu Sans'})
    def save(fig,name):
        fig.tight_layout();fig.savefig(o/(name+'.png'),bbox_inches='tight');fig.savefig(o/(name+'.svg'),bbox_inches='tight');plt.close(fig)
    x=a[(a.scheme=='split_path')&(a.variable=='pressure')&(a.status=='ok')]
    fig,ax=plt.subplots(figsize=(6,4))
    for dt,g in x.groupby('dt_s'):
        g=g.sort_values('cells');ax.plot(g.cells,g.upper_water_change_mm,'o-',label=f'{dt:g} s')
    ax.set(xlabel='Number of cells',ylabel='Upper-half water gain (mm)',xscale='log');ax.set_xticks(sorted(x.cells.unique()),labels=[str(v) for v in sorted(x.cells.unique())]);ax.legend();save(fig,'Fig01_spatiotemporal_gain')
    fig,ax=plt.subplots(figsize=(5,5.5));g=b[(b.scheme=='split_path')&(b.variable=='pressure')&(b.dt_s==450)]
    for n,x in g.groupby('cells'):ax.plot(x.total_water,x.depth_m,label=f'{n} cells')
    ax.invert_yaxis();ax.set(xlabel='Total water (water-equivalent fraction)',ylabel='Depth (m)');ax.legend();save(fig,'Fig02_water_profiles')
    fig,ax=plt.subplots(figsize=(5.8,4));ax.loglog(tr.cells,tr.pressure_rmse_m,'o-');ax.set(xlabel='Number of cells (time step also refined)',ylabel='Pressure-head RMSE (m)');ax.set_xticks(tr.cells,labels=[str(v) for v in tr.cells]);save(fig,'Fig03_saturated_diffusion')
    fig,ax=plt.subplots(figsize=(7,4));g=a[(a.dt_s==900)&(a.status=='ok')];idx=g.groupby(['scheme','cells']).variable.nunique();pairs=idx[idx==2].index;labels=[f'{s}\n{n}' for s,n in pairs];xx=np.arange(len(pairs));
    for v,off in [('water',-.18),('pressure',.18)]:
        y=[g[(g.scheme==s)&(g.cells==n)&(g.variable==v)].iloc[0].rejected_steps for s,n in pairs];ax.bar(xx+off,y,.35,label=v)
    ax.set_xticks(xx,labels);ax.set_ylabel('Rejected attempts (successful runs)');ax.legend();save(fig,'Fig04_solver_rejections')
    if (p/'pressure_field_scores.csv').exists():
        f=pd.read_csv(p/'pressure_field_scores.csv');f=f[f.status=='ok'];
        for col,unit in [('temperature_rmse_C','Temperature RMSE (°C)'),('apparent_moisture_rmse','Apparent moisture RMSE')]:
            if len(f):
                fig,ax=plt.subplots(figsize=(6,4));z=f.groupby('scheme')[col].mean();ax.bar(z.index,z.values);ax.set_ylabel(unit);save(fig,'Fig05_'+col)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--results',required=True);p.add_argument('--out',required=True);a=p.parse_args();main(a.results,a.out)
