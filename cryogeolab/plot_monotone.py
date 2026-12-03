"""Independent plots; raw plotted values in the companion CSVs."""
import argparse
from pathlib import Path
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def main(results,out):
    r=Path(results);o=Path(out);o.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':True,'axes.spines.right':True,'svg.fonttype':'none'})
    def save(fig,name):
        fig.tight_layout();fig.savefig(o/(name+'.png'),dpi=300);fig.savefig(o/(name+'.svg'));plt.close(fig)
    a=pd.read_csv(r/'flux_monotonicity.csv');
    if (r/'series_monotonicity.csv').exists():a=pd.concat([a,pd.read_csv(r/'series_monotonicity.csv')]);
    a=a[a.group=='all'];fig,ax=plt.subplots(figsize=(7,4.4))
    for name,g in a.groupby('scheme'):ax.plot(g.order,100*g.fraction,'o-',label=name)
    ax.set(xlabel='Gauss quadrature order',ylabel='Monotonicity violations (%)',xticks=[6,12,24,48]);ax.legend(frameon=False);save(fig,'Fig01_monotonicity')
    q=pd.read_csv(r/'quadrature.csv');fig,ax=plt.subplots(figsize=(6,4.4));ax.boxplot([np.maximum(q[q.order==n].relative_error,1e-16) for n in [6,12,24,48]]);ax.set_xticks([1,2,3,4],[6,12,24,48]);ax.set(yscale='log',xlabel='Gauss quadrature order',ylabel='Relative integration error');save(fig,'Fig02_quadrature')
    s=pd.read_csv(r/'freeze_scores.csv');p=pd.read_csv(r/'freeze_profiles.csv')
    if (r/'series_scores.csv').exists():s=pd.concat([s,pd.read_csv(r/'series_scores.csv')]);p=pd.concat([p,pd.read_csv(r/'series_profiles.csv')])
    def baseline(d):return d[(d.dt_s==450)&(d.width_C==0)&(d.impedance==7)&(d['mode']=='adaptive')]
    s0=baseline(s);p0=baseline(p);fig,ax=plt.subplots(figsize=(7,4.4))
    for (name,order),g in s0.groupby(['scheme','order']):
        g=g[g.status=='ok'].sort_values('cells');ax.plot(g.cells,g.upper_water_change_mm,'o-',label=f'{name}, Q{order}')
    ax.set(xlabel='Number of cells',ylabel='Upper-half water gain (mm)',xscale='log',xticks=[40,80,160,320,640]);ax.set_xticklabels([40,80,160,320,640]);ax.legend(frameon=False,fontsize=8);save(fig,'Fig03_water_gain')
    for name in ['split_path','kirchhoff','series']:
        g=p0[(p0.scheme==name)&(p0.order==(24 if name=='series' else 12))];fig,ax=plt.subplots(figsize=(5.5,6))
        for n,x in g.groupby('cells'):ax.plot(x.total_water,x.depth_m*1000,label=str(n))
        if not len(g):plt.close(fig);continue
        ax.invert_yaxis();ax.set(xlabel='Total water equivalent (m³/m³)',ylabel='Depth (mm)');ax.legend(title='Cells',frameon=False);save(fig,'Fig04_profiles_'+name)
    d=pd.read_csv(r/'combined_refinement.csv');fig,ax=plt.subplots(figsize=(6,4.4))
    for (name,order),g in d.groupby(['scheme','order']):ax.plot(g.fine,g.total_water_rmse,'o-',label=f'{name}, Q{order}')
    ax.set(xlabel='Fine-grid cells',ylabel='Water profile RMSE (m³/m³)');ax.legend(frameon=False);save(fig,'Fig05_profile_rmse')
    a=pd.read_csv(r/'archived_profile_audit.csv');fig,ax=plt.subplots(figsize=(6,4.4))
    for name,g in a[a.order==48].groupby('scheme'):ax.plot(g.cells,100*g.fraction,'o-',label=name)
    ax.set(xlabel='Archived v0.8.2 grid cells',ylabel='Monotonicity violations (%)');ax.legend(frameon=False);save(fig,'Fig06_archived_profiles')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--results',required=True);p.add_argument('--out',required=True);a=p.parse_args();main(a.results,a.out)
