"""Standalone plotting from v094 saved tables."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def run(out):
    out=Path(out);dest=out/'figures';dest.mkdir(exist_ok=True)
    s=pd.read_csv(out/'scores.csv');p=pd.read_csv(out/'profiles.csv');m=pd.read_csv(out/'patch_metrics.csv');l=pd.read_csv(out/'ledger.csv')
    plt.rcParams.update({'font.size':11,'axes.labelsize':11,'axes.titlesize':12,'svg.fonttype':'none','savefig.dpi':240})
    def save(fig,name):
        for ext in ('png','svg'):fig.savefig(dest/f'{name}.{ext}',bbox_inches='tight')
        plt.close(fig)
    fig,ax=plt.subplots(figsize=(5.5,4),layout='constrained')
    for group,label in [('space_time','Linear diffusion'),('phase_mms','Phase-change MMS')]:
        a=s[s.group==group];ax.loglog(1/a.nx,a.rmse_C,'o-',label=label)
    ax.set(xlabel='Inverse horizontal cell count',ylabel='Temperature RMSE (°C)');ax.grid(True,which='both',alpha=.2);ax.legend(frameon=False);save(fig,'Fig01_spacetime_convergence')
    a=s[s.group=='time'];fig,ax=plt.subplots(figsize=(5.5,4),layout='constrained');ax.loglog(a.dt_s,a.rmse_C,'o-');ax.set(xlabel='Time step (s)',ylabel='Temperature RMSE (°C)');ax.grid(True,which='both',alpha=.2);save(fig,'Fig02_temporal_convergence')
    for time,tag in [(21600,'freeze'),(43200,'thaw')]:
        a=p[(p.case=='patch_48')&(p.time_s==time)].sort_values(['iz','ix']);nx=a.ix.nunique();nz=a.iz.nunique();x=a.x_m.unique();z=a.z_m.unique();t=a.temperature_C.to_numpy().reshape(nz,nx);f=a.liquid_fraction.to_numpy().reshape(nz,nx)
        for vals,name,label,lim,cmap in [(t,'temperature','Temperature (°C)',(-5,3),'coolwarm'),(1-f,'ice_fraction','Frozen fraction of phase inventory',(0,1),'Blues')]:
            fig,ax=plt.subplots(figsize=(6.2,4.1),layout='constrained');im=ax.pcolormesh(x,z,vals,shading='nearest',vmin=lim[0],vmax=lim[1],cmap=cmap)
            if name=='temperature' and t.min()<0<t.max():ax.contour(x,z,t,[0],colors='k',linewidths=.8)
            from matplotlib.patches import Rectangle
            ax.add_patch(Rectangle((.2,.15),.2,.15,fill=False,edgecolor='0.25',linestyle='--',linewidth=1.1));ax.set(xlabel='Horizontal distance (m)',ylabel='Elevation (m)',aspect='equal',xlim=(0,.6),ylim=(0,.4));fig.colorbar(im,ax=ax,label=label);save(fig,f'Fig_{tag}_{name}')
    for col,ylabel,name in [('ice_equivalent_kg_m','Ice-equivalent mass (kg/m)','Fig07_patch_ice'),('max_lateral_heat_flux_W_m2','Maximum lateral heat flux (W/m²)','Fig08_patch_lateral_flux')]:
        fig,ax=plt.subplots(figsize=(5.5,4),layout='constrained')
        for case,a in m.groupby('case'):ax.plot(a.time_s/3600,a[col],'o-',label=case.replace('patch_','')+' x-grid cells')
        ax.axvline(6,ls='--',color='0.5',lw=1);ax.set(xlabel='Time (h)',ylabel=ylabel);ax.legend(frameon=False);save(fig,name)
    a=l[l.case=='patch_48'];fig,ax=plt.subplots(figsize=(5.5,4),layout='constrained');ax.plot(a.time_s/3600,(a.energy_J_m-a.initial_energy_J_m)/1e6,label='Stored enthalpy change');ax.plot(a.time_s/3600,a.cumulative_input_J_m/1e6,'--',label='Integrated boundary heat');ax.set(xlabel='Time (h)',ylabel='Energy per unit depth (MJ/m)');ax.legend(frameon=False);save(fig,'Fig09_patch_budget')

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--out',required=True);run(a.parse_args().out)
