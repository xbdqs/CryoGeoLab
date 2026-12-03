"""Independent figures for the v0.8.1 benchmark."""
import argparse
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def main(results,out):
    r=Path(results);o=Path(out);o.mkdir(parents=True,exist_ok=True);a=pd.read_csv(r/'face_scores.csv');b=pd.read_csv(r/'isothermal_face_reference.csv');p=pd.read_csv(r/'face_profiles.csv')
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':True,'axes.spines.right':True,'svg.fonttype':'none'})
    def save(fig,name):
        for ext in ('png','svg'):fig.savefig(o/f'{name}.{ext}',dpi=300,bbox_inches='tight')
        plt.close(fig)
    for dt in (900,450):
        fig,ax=plt.subplots(figsize=(7,4.5),layout='constrained')
        for scheme,g in a[(a.dt_s==dt)&(a.quadrature_order==12)].groupby('scheme',sort=False):
            g=g.sort_values('cells');line=ax.plot(g.cells,g.upper_water_change_mm,'o-',label=scheme)[0];fail=g[g.status!='ok'];ax.scatter(fail.cells,[.025]*len(fail),marker='x',color=line.get_color(),s=50)
        ax.set(xscale='log',xlabel='Number of cells',ylabel='Upper-half water gain (mm)',title=f'Nominal time step = {dt} s');ax.set_xticks([20,40,80,160,320],labels=['20','40','80','160','320']);ax.legend(fontsize=8,ncol=2);ax.text(.02,.98,'×: failed, not a zero water gain',transform=ax.transAxes,va='top',fontsize=8);save(fig,f'Fig01_refinement_{dt}s')
    fig,ax=plt.subplots(figsize=(7,4.5),layout='constrained')
    for s,g in p[(p.cells==160)&(p.dt_s==900)&(p.quadrature_order==12)].groupby('scheme',sort=False):ax.plot(g.total_water,g.depth_m,label=s)
    ax.set(xlabel='Total water (water-equivalent volume fraction)',ylabel='Depth (m)');ax.invert_yaxis();ax.legend();save(fig,'Fig02_water_profiles')
    fig,ax=plt.subplots(figsize=(7,4.5),layout='constrained')
    for s,g in b.groupby('scheme',sort=False):ax.plot(range(1,len(g)+1),g.relative_error.clip(lower=1e-15),'o-',label=s)
    ax.set(yscale='log',xlabel='Isothermal head-contrast case',ylabel='Relative face-flux error');ax.set_xticks([1,2,3,4]);ax.legend(fontsize=8);save(fig,'Fig03_isothermal_face_accuracy')
    field=r/'face_field_scores.csv'
    if field.exists():
        f=pd.read_csv(field);f=f[f.status=='ok'];n=f.groupby('scheme').size();f=f[f.scheme.isin(n[n==4].index)];
        for col,label in [('temperature_rmse_C','Temperature RMSE (°C)'),('apparent_moisture_rmse','Apparent-moisture RMSE')]:
            fig,ax=plt.subplots(figsize=(6.5,4),layout='constrained');g=f.groupby('scheme')[col].mean();ax.bar(g.index,g.values);ax.set(ylabel=label);save(fig,'Fig04_'+col)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--results',required=True);p.add_argument('--out',required=True);a=p.parse_args();main(a.results,a.out)
