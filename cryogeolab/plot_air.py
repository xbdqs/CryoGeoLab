"""Independent reproducible plots of v0935 outputs."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

def run(out,observations=None):
    out=Path(out);d=out/'figures';d.mkdir(exist_ok=True)
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none'})
    def save(fig,name):
        for ext in ['png','svg']:fig.savefig(d/f'{name}.{ext}',dpi=220,bbox_inches='tight')
        plt.close(fig)
    p=pd.read_csv(out/'initial_profiles.csv');fig,ax=plt.subplots(figsize=(5,4.4));
    for k,a in p.groupby('test'):ax.plot(a.raw_ratio*100,a.elevation_mm,'o-',ms=2,label=f'Test {k}')
    ax.axvline(100,c='.4',ls='--');ax.set(xlabel='Initial MRI liquid-water / nominal porosity (%)',ylabel='Elevation (mm)');ax.legend();save(fig,'Fig01_initial_profile')
    s=pd.read_csv(out/'scores.csv');e=s[s.regime=='early'].sort_values('objective');l=s[s.regime=='later'].set_index('case').loc[e.case];fig,ax=plt.subplots(figsize=(7,5));y=np.arange(len(e));ax.barh(y-.19,e.objective,.38,label='0–600 min');ax.barh(y+.19,l.objective,.38,label='600–1700 min');ax.set_yticks(y,e.case);ax.invert_yaxis();ax.set_xlabel('Normalized four-variable RMSE');ax.legend();save(fig,'Fig02_objectives')
    h=pd.read_csv(out/'history.csv');v=pd.read_csv(out/'volume_partition.csv');obs=Path(observations) if observations else Path(__file__).resolve().parents[1]/'results/v0931';he=pd.read_csv(obs/'heave_transfer_predictions.csv').query('train_test==3 and heldout_test==4');u=pd.read_csv(obs/'uptake_pairs.csv').query('test==4');
    cases=['base','warm','profile','weight05','resistance'];
    for field,obsval,obsdf,ylabel,name in [('heave_mm','observed_mm',he,'Heave (mm)','Fig03_heave'),('net_water_kg_m2','uptake_mm',u,'Net water uptake (mm equivalent)','Fig04_uptake')]:
        fig,ax=plt.subplots(figsize=(6.5,4));
        for case in cases:
            a=h[h.case==case];ax.plot(a.time_s/60,a[field],label=case)
        a=obsdf[obsdf.time_min<=1700];ax.scatter(a.time_min,a[obsval],s=9,c='k',label='Observed',zorder=4);ax.axvline(600,c='.5',ls=':');ax.set(xlabel='Time (min)',ylabel=ylabel);ax.legend(ncol=2,fontsize=8);save(fig,name)
    a=v[v.case=='profile'];fig,ax=plt.subplots(figsize=(6,4));
    for col,label in [('air_mm','Change in gas volume'),('ice_excess_mm','Change in ice excess volume'),('liquid_compression_mm','Liquid compression')]:ax.plot(a.time_min,a[col]-a[col].iloc[0],label=label)
    ax.plot(a.time_min,a.heave_mm-a.uptake_mm,'k--',label='Heave − net uptake');ax.set(xlabel='Time (min)',ylabel='Volume-equivalent thickness (mm)');ax.legend(fontsize=8);save(fig,'Fig05_volume_partition')
    a=pd.read_csv(out/'warm_decline.csv');a=a[a.elevation_mm==20];fig,ax=plt.subplots(figsize=(6.5,4));ax.barh(a.case,a.pred_decline_pp,label='Simulated');ax.axvline(a.obs_decline_pp.iloc[0],ls='--',c='k',label='Observed');ax.set_xlabel('Liquid-water decrease at 20 mm (percentage points)');ax.legend();save(fig,'Fig06_warm_decline')
    if (out/'transfer_heave.csv').exists():
        a=pd.read_csv(out/'transfer_heave.csv');fig,ax=plt.subplots(figsize=(6.5,4));
        for case,b in a.groupby('case'):ax.plot(b.time_min,b.pred_mm,label=case)
        b=a[a.case==a.case.iloc[0]];ax.scatter(b.time_min,b.obs_mm,s=8,c='k',label='Test 3 observed');ax.plot(b.time_min,b.empirical_mm,'--',label='Empirical Test 4 → 3');ax.set(xlabel='Time (min)',ylabel='Heave (mm)');ax.legend(fontsize=8);save(fig,'Fig07_transfer_heave')
        a=pd.read_csv(out/'transfer_scores.csv');fig,ax=plt.subplots(figsize=(6,4));
        for k,b in a.groupby('case'):ax.plot(b.regime,b.water_profile_rmse_pp,'o-',label=k)
        ax.set(ylabel='Liquid-water profile RMSE (percentage points)');ax.legend(fontsize=8);save(fig,'Fig08_transfer_water')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument("--observations");a=p.parse_args();run(a.out,a.observations)
