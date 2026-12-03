"""Independent publication figures from saved CSV data."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def run(out):
    out=Path(out);figs=out/'figures';figs.mkdir(exist_ok=True);plt.rcParams.update({'font.size':11,'axes.spines.top':True,'axes.spines.right':True,'svg.fonttype':'none'})
    def save(fig,name):
        fig.tight_layout();fig.savefig(figs/(name+'.png'),dpi=300);fig.savefig(figs/(name+'.svg'));plt.close(fig)
    s=pd.read_csv(out/'scores.csv');sp=pd.read_csv(out/'spatial_truncation.csv');tr=pd.read_csv(out/'adaptive_trace.csv');p=pd.read_csv(out/'profiles.csv');m=pd.read_csv(out/'combined_metrics.csv');f=pd.read_csv(out/'face_mobility.csv');l=pd.read_csv(out/'ledger.csv')
    for field,unit in [('head_rmse','m'),('T_rmse','°C')]:
        fig,ax=plt.subplots(figsize=(5.5,4));
        for scheme in ['upwind','centered']:
            d=s[s.case.str.startswith('mms_'+scheme)];ax.loglog(d.nx,d[field],'-o',label=scheme)
        ax.set(xlabel='Cells per direction',ylabel=f'RMSE ({unit})');ax.legend();ax.grid(alpha=.25);save(fig,'Fig_MMS_'+field)
    for field,unit in [('water_RMSE','s⁻¹'),('heat_RMSE','W m⁻³')]:
        fig,ax=plt.subplots(figsize=(5.5,4));
        for scheme,d in sp.groupby('scheme'):ax.loglog(d.n,d[field],'-o',label=scheme)
        ax.set(xlabel='Cells per direction',ylabel=f'Spatial residual RMSE ({unit})');ax.legend();ax.grid(alpha=.25);save(fig,'Fig_spatial_'+field)
    fig,ax=plt.subplots(figsize=(5.5,4));d=s[s.case.str.startswith('time_') & (s.case!='time_reference')];ax.loglog(d.dt_initial_s,d.head_rmse,'-o');ax.set(xlabel='Time step (s)',ylabel='Head RMSE against fine-time reference (m)');ax.grid(alpha=.25);save(fig,'Fig_time_convergence')
    fig,ax=plt.subplots(figsize=(6,4));
    for name,d in tr.groupby('case'):
        a=d[d.accepted];r=d[~d.accepted];ax.plot(a.start_s,a.dt_s,'.-',label=name);ax.scatter(r.start_s,r.dt_s,marker='x',s=35)
    ax.set(xlabel='Time (s)',ylabel='Trial interval (s)',yscale='log');ax.legend();save(fig,'Fig_adaptive_steps')
    fig,ax=plt.subplots(figsize=(5.5,4));
    for temp,d in f.groupby('T_C'):ax.plot(d.head_left-d.head_right,100*d.relative_error,'-o',label=f'{temp:g} °C')
    ax.set(xlabel='Head difference (m)',ylabel='Harmonic mobility bias (%)');ax.legend();save(fig,'Fig_face_mobility')
    for field,ylabel in [('ice_kg_m','Ice mass (kg/m)'),('water_L_m','Net water input (L/m)')]:
        fig,ax=plt.subplots(figsize=(5.5,4));
        for name,d in m[m.case.str.startswith('patch_')].groupby('case'):ax.plot(d.time_s/60,d[field],'-o',label=name)
        ax.set(xlabel='Time (min)',ylabel=ylabel);ax.legend();save(fig,'Fig_patch_'+field)
    for field,label in [('T_C','Temperature (°C)'),('ice','Ice water equivalent')]:
        d=p[(p.case=='patch_80') & (p.time_s==3600)];
        if d.empty:continue
        fig,ax=plt.subplots(figsize=(6,4));a=d.pivot(index='z_m',columns='x_m',values=field);im=ax.pcolormesh(a.columns,a.index,a.values,shading='nearest');fig.colorbar(im,ax=ax,label=label);ax.set(xlabel='x (m)',ylabel='z (m)',aspect='equal');save(fig,'Fig_patch80_'+field)
    fig,ax=plt.subplots(figsize=(5.5,4));
    for name,d in l[l.case.str.startswith('patch_')].groupby('case'):ax.semilogy(d.time_s/60,np.maximum(d.local_scaled,1e-18),label=name)
    ax.set(xlabel='Time (min)',ylabel='Maximum local scaled residual');ax.legend();save(fig,'Fig_local_budget')
    d=pd.read_csv(out/'advection_spatial.csv');fig,ax=plt.subplots(figsize=(5.5,4))
    for name,g in d.groupby('scheme'):ax.loglog(g.n,g.sensible_advection_rmse_W_m3,'-o',label=name)
    ax.set(xlabel='Cells per direction',ylabel='Sensible advective divergence RMSE (W/m³)');ax.legend();save(fig,'Fig_advection_spatial')
    d=pd.read_csv(out/'adaptive_freeze_ledger.csv');fig,ax=plt.subplots(figsize=(5.5,4))
    for name,g in d.groupby('case'):ax.plot(g.time_s/60,g.ice_kg_m,label=name)
    ax.set(xlabel='Time (min)',ylabel='Ice mass (kg/m)');ax.legend();save(fig,'Fig_adaptive_freeze_ice')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);run(p.parse_args().out)
