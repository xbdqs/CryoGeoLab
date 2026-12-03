"""Independent figures from benchmark CSV outputs."""
import argparse
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def main(results,out):
    r=Path(results);o=Path(out);o.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':True,'axes.spines.right':True,'svg.fonttype':'none'})
    def save(fig,name):
        fig.tight_layout();fig.savefig(o/(name+'.png'),dpi=300);fig.savefig(o/(name+'.svg'));plt.close(fig)
    p=pd.read_csv(r/'controlled_profiles.csv');p=p[p.cells==80];labels={'coupled':'Coupled','no_ice_impedance':'No ice impedance','no_water_flow':'Fixed water'}
    for col,xlab,name in [('total_water','Total water equivalent (m³ m⁻³)','Fig01_total_water'),('temperature_C','Temperature (°C)','Fig02_temperature'),('ice_equiv','Ice water equivalent (m³ m⁻³)','Fig03_ice')]:
        fig,ax=plt.subplots(figsize=(5,4.4))
        for m,g in p.groupby('case'):ax.plot(g[col],g.depth_m,label=labels[m])
        ax.invert_yaxis();ax.set(xlabel=xlab,ylabel='Depth (m)');ax.legend(fontsize=9);save(fig,name)
    h=pd.read_csv(r/'controlled_histories.csv');fig,ax=plt.subplots(figsize=(6,4))
    for m,g in h.groupby('case'):ax.plot(g.hour,g.upper_water_change_mm,label=labels[m])
    ax.set(xlabel='Time (h)',ylabel='Upper-half water gain (mm)');ax.legend(fontsize=9);save(fig,'Fig04_water_gain')
    p=pd.read_csv(r/'field_predictions.csv');p['date']=pd.to_datetime(p.date)
    for (region,depth),g in p.groupby(['region','depth_m']):
        for obs,pred,y,name in [('observed_temperature_C','pred_temperature_C','Temperature (°C)','temperature'),('observed_sensor_moisture','pred_liquid_water','Water content (m³ m⁻³)','moisture')]:
            fig,ax=plt.subplots(figsize=(6,3.6));a=g[g.model=='fixed_water'];ax.plot(a.date,a[obs],label='Observed',color='black',lw=1.8)
            for m,v in g.groupby('model'):ax.plot(v.date,v[pred],label={'closed_coupled':'Closed coupled','fixed_water':'Fixed water'}[m],ls='--' if m=='fixed_water' else '-')
            ax.set(xlabel='Date',ylabel=y,title=f'{region}, {depth:g} m');fig.autofmt_xdate();ax.legend(fontsize=9);save(fig,f'Fig_field_{region}_{depth:g}_{name}')
    p=pd.read_csv(r/'steady_advection_profiles.csv');fig,ax=plt.subplots(figsize=(5,4))
    for n,g in p.groupby('cells'):ax.plot(g.simulated_C,g.depth_m,label=f'{n} cells')
    g=p[p.cells==80];ax.plot(g.exact_C,g.depth_m,'k--',label='Exact');ax.invert_yaxis();ax.set(xlabel='Temperature (°C)',ylabel='Depth (m)');ax.legend(fontsize=9);save(fig,'Fig05_steady_advection')
    a=pd.read_csv(r/'refinement_scores.csv');fig,ax=plt.subplots(figsize=(5,4));g=a[a.dt_s==900].sort_values('cells');ax.plot(g.cells,g.upper_water_change_mm,'o-');ax.set(xlabel='Cells (900 s time step)',ylabel='Upper-half water gain (mm)');save(fig,'Fig06_spatial_refinement')
    fig,ax=plt.subplots(figsize=(5,4));g=a[a.cells==40].sort_values('dt_s');ax.plot(g.dt_s,g.upper_water_change_mm,'o-');ax.set(xlabel='Time step (s; 40 cells)',ylabel='Upper-half water gain (mm)');save(fig,'Fig07_temporal_refinement')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--results',required=True);p.add_argument('--out',required=True);a=p.parse_args();main(a.results,a.out)
