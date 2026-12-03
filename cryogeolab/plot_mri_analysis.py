"""Independent PNG/SVG figures from v0.9.3.1 CSV outputs."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

def run(out):
    out=Path(out);figdir=out/'figures';figdir.mkdir(exist_ok=True)
    plt.rcParams.update({'font.size':10,'svg.fonttype':'none','axes.spines.top':True,'axes.spines.right':True,'figure.dpi':140})
    def read(name):return pd.read_csv(out/name)
    def save(fig,name):
        fig.tight_layout();fig.savefig(figdir/(name+'.png'),dpi=240);fig.savefig(figdir/(name+'.svg'));plt.close(fig)
    d=read('test4_front_series.csv');ref=read('thermal_front_comparison.csv');fig,ax=plt.subplots(figsize=(6.6,4));ax.plot(d.time_min,d.mri20_elevation_mm,label='MRI: 20% threshold');ax.plot(d.time_min,d.thermal_elevation_mm,label='Reconstructed 0 °C');ax.scatter(ref.time_min,ref.reported_thermal_elevation_mm,facecolors='none',edgecolors='k',label='Published thermal front',zorder=5);ax.axvline(1700,ls='--',c='.5');ax.set(xlabel='Time (min)',ylabel='Elevation from bottom (mm)',ylim=(-3,104));ax.legend();save(fig,'Fig01_front_definitions')
    d=read('test4_paired.csv');fig,ax=plt.subplots(figsize=(6.5,4));
    for z,g in d.groupby('elevation_mm'):ax.plot(g.time_min,g.theta_pct,label=f'{z:g} mm')
    ax.axvline(1700,ls='--',c='.5');ax.set(xlabel='Time (min)',ylabel='MRI liquid water content (%)');ax.legend(ncol=2);save(fig,'Fig02_water_time')
    fig,ax=plt.subplots(figsize=(6.5,4));
    for z,g in d[d.time_min<=1700].groupby('elevation_mm'):ax.plot(g.temperature_C,g.theta_pct,label=f'{z:g} mm',alpha=.8)
    ax.axvline(0,c='.5',ls='--');ax.set(xlabel='Temperature (°C)',ylabel='MRI liquid water content (%)');ax.legend(ncol=2);save(fig,'Fig03_water_temperature')
    d=read('profiles_long.csv');
    for i,g in d[(d.stage=='Freezing')&d.nominal_sample].groupby('test'):
        fig,ax=plt.subplots(figsize=(5.4,4.5));
        for t,v in g.groupby('time_min'):ax.plot(v.theta_pct,v.elevation_mm,label=f'{t:g} min')
        ax.axvline(20,ls='--',c='.5');ax.set(xlabel='MRI liquid water content (%)',ylabel='Elevation from bottom (mm)',title=f'Test {i}');ax.legend(fontsize=8);save(fig,f'Fig04_test{i}_profiles')
    d=read('thermal_predictions.csv');
    for z in [20,40,60,80]:
        fig,ax=plt.subplots(figsize=(6.6,4));g=d[d.elevation_mm==z];o=g[g.model=='diffusion'];ax.plot(o.time_min,o.observed_C,label='Observed',c='k',lw=1.2)
        for model,v in g.groupby('model'):ax.plot(v.time_min,v.predicted_C,label=model.replace('_',' + '))
        ax.axvline(600,ls='--',c='.5');ax.axvline(1700,ls=':',c='.5');ax.set(xlabel='Time (min)',ylabel='Temperature (°C)',title=f'Elevation {z} mm');ax.legend();save(fig,f'Fig05_thermal_{z}mm')
    d=read('heave_transfer_predictions.csv');
    for (a,b),g in d.groupby(['train_test','heldout_test']):
        fig,ax=plt.subplots(figsize=(6.2,3.8));ax.plot(g.time_min,g.observed_mm,label=f'Test {b} observed',alpha=.7);ax.plot(g.time_min,g.predicted_mm,label=f'Test {a} fitted transfer');ax.set(xlabel='Time (min)',ylabel='Heave (mm)');ax.legend();save(fig,f'Fig06_heave_{a}_to_{b}')
    d=read('uptake_pairs.csv');fig,ax=plt.subplots(figsize=(5,4.5));
    for i,g in d.groupby('test'):ax.scatter(g.uptake_mm,g.heave_mm,label=f'Test {i}')
    ax.plot([0,3.2],[0,3.2],ls='--',c='.5',label='1:1');ax.set(xlabel='Water uptake (mm)',ylabel='Heave (mm)');ax.legend();save(fig,'Fig07_uptake_heave')
    d=read('water_response_scores.csv');fig,ax=plt.subplots(figsize=(6.2,4));
    for m,g in d.groupby('model'):ax.plot(g.heldout_elevation_mm,g.heldout_rmse_pp,'o-',label=m.replace('_',' + '))
    ax.set(xlabel='Held-out elevation (mm)',ylabel='Liquid water RMSE (percentage points)');ax.legend();save(fig,'Fig08_water_response_holdout')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);a=p.parse_args();run(a.out)
