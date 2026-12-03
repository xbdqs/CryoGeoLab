import argparse
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

def run(out):
    out=Path(out);dest=out/'figures';dest.mkdir(exist_ok=True);p=pd.read_csv(out/'profiles.csv');d=pd.read_csv(out/'patch_metrics.csv');s=pd.read_csv(out/'scores.csv');l=pd.read_csv(out/'ledger.csv');plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none'})
    def save(fig,name):
        for ext in ('png','svg'):fig.savefig(dest/f'{name}.{ext}',dpi=200,bbox_inches='tight')
        plt.close(fig)
    fig,ax=plt.subplots(figsize=(5,3.4));f=s[s.group=='diffusion'];ax.loglog([8,16,32],f.head_rmse_m,'o-',label='Numerical error');ax.loglog([8,16,32],f.head_rmse_m.iloc[0]*(8/np.array([8,16,32]))**2,'--',label='Second-order guide');ax.set(xlabel='Cells per direction',ylabel='Head RMSE (m)');ax.legend();save(fig,'Fig01_diffusion')
    for var,title,unit,cmap in [('temperature_C','Temperature','°C','coolwarm'),('water','Total water equivalent','m³/m³','viridis'),('ice_equivalent','Ice water equivalent','m³/m³','Blues'),('liquid_head_m','Liquid pressure head','m','viridis')]:
        f=p[(p.case=='open40')&(p.time_s==3600)].sort_values(['iz','ix']);g=f.pivot(index='z_m',columns='x_m',values=var);fig,ax=plt.subplots(figsize=(5.5,3.5));im=ax.pcolormesh(g.columns,g.index,g.values,shading='nearest',cmap=cmap);fig.colorbar(im,ax=ax,label=unit);ax.set(xlabel='Horizontal distance (m)',ylabel='Elevation (m)',title=title+' at 60 min');ax.set_aspect('equal');save(fig,'Fig_'+var)
    for var,label,filename in [('water_change_m2','Net water input (L/m)','Fig06_uptake'),('ice_kg_m','Ice equivalent mass (kg/m)','Fig07_ice'),('mean_abs_horizontal_flux_m_s','Mean absolute lateral Darcy flux (m/s)','Fig08_lateral')]:
        fig,ax=plt.subplots(figsize=(5.5,3.5))
        for name,f in d.groupby('case',sort=False):ax.plot(f.time_s/60,f[var]*(1000 if var=='water_change_m2' else 1),marker='o',label=name)
        ax.axvline(60,color='.5',ls='--',lw=1);ax.set(xlabel='Time (min)',ylabel=label);ax.legend(fontsize=8);save(fig,filename)
    fig,ax=plt.subplots(figsize=(5.5,3.5))
    for name,f in l[l.case.isin(d.case.unique())].groupby('case',sort=False):ax.plot(f.time_s/60,f.energy_J_m-f.initial_energy_J_m-f.cumulative_heat_J_m,label=name)
    ax.set(xlabel='Time (min)',ylabel='Cumulative energy residual (J/m)');ax.legend(fontsize=8);save(fig,'Fig09_energy_budget')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);run(p.parse_args().out)
