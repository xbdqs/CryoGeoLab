"""Independent figure exports from archived CSV, with no simulated observations."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
from .coupled_ice_benchmark import obs_data
from .gas_network_benchmark import ROOT

def run(out,obs):
    out=Path(out);obs=Path(obs);figdir=out/'figures';figdir.mkdir(exist_ok=True)
    h=pd.read_csv(out/'history.csv');s=pd.read_csv(out/'scores.csv');r=pd.read_csv(out/'warm_reference.csv').iloc[0];m=pd.read_csv(out/'mri_scores.csv');w=pd.read_csv(out/'warm_decline.csv');p=pd.read_csv(out/'mri_predictions.csv');temp,water,heave,u=obs_data(obs)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':True,'axes.spines.right':True,'svg.fonttype':'none','figure.dpi':120})
    def save(fig,ax,name,xlabel,ylabel):
        ax.set(xlabel=xlabel,ylabel=ylabel);ax.grid(alpha=.2);fig.tight_layout()
        for ext in ['png','svg']:fig.savefig(figdir/f'{name}.{ext}',dpi=300,bbox_inches='tight')
        plt.close(fig)
    def line(cases,col,name,ylabel,ref=None,obsdata=None):
        fig,ax=plt.subplots(figsize=(6.4,4.1))
        for case in cases:
            a=h[h.case==case];ax.plot(a.time_s/60,a[col],label=case.replace('_',' '))
        if ref is not None:ax.axhline(ref,ls='--',color='black',label='equilibrium reference')
        if obsdata is not None:ax.scatter(obsdata[0],obsdata[1],s=14,c='black',label='Observed',zorder=5)
        ax.legend(fontsize=8,loc='best');save(fig,ax,name,'Time (min)',ylabel)
    line(['warm_equilibrium'],'reservoir_pressure_pa','Fig01_equilibrium','Reservoir gauge pressure (Pa)',r.reference_pressure_pa)
    line(['warm_vent'],'air_mm','Fig02_warm_vent','Air equivalent thickness (mm)')
    line(['fixed','finite','finite_stiff','recharged','vented','sealed'],'net_water_kg_m2','Fig03_control_uptake','Water uptake (kg m$^{-2}$)')
    line(['finite','finite_stiff','recharged'],'reservoir_pressure_pa','Fig04_reservoir_pressure','Reservoir gauge pressure (Pa)')
    line(['cycle'],'heave_mm','Fig05_cycle','Height change (mm)')
    cases=['mri_fixed','mri_finite','mri_recharged','mri_vent','mri_capillary','mri_weight05']
    hh=heave[heave.index<=1700]
    line(cases,'heave_mm','Fig06_mri_heave','Height change (mm)',obsdata=(hh.index[::20],hh.observed_mm.iloc[::20]))
    line(cases,'net_water_kg_m2','Fig07_mri_uptake','Water uptake (mm water equivalent)',obsdata=(u.index,u.uptake_mm))
    line(cases,'air_mm','Fig08_mri_air','Air equivalent thickness (mm)')
    fig,ax=plt.subplots(figsize=(6.4,4.1));a=w[w.elevation_mm==20];x=range(len(a));ax.bar([v-.2 for v in x],a.obs_decline_pp,.4,label='Observed');ax.bar([v+.2 for v in x],a.pred_decline_pp,.4,label='Model');ax.set_xticks(list(x),a.case.str.replace('mri_',''),rotation=20,ha='right');ax.legend();save(fig,ax,'Fig09_warm_decline','Case (20 mm elevation)','Water decline (percentage points)')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--observations',default=str(ROOT/'results/v0931'));a=p.parse_args();run(a.out,a.observations)
