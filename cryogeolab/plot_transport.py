"""Standalone plots from v050 CSV outputs."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

def main():
    p=argparse.ArgumentParser();p.add_argument('--results',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    def read(n):return pd.read_csv(a.results/(n+'.csv'))
    def save(fig,n):
        fig.tight_layout()
        for ext in ['png','svg']:fig.savefig(a.out/(n+'.'+ext),dpi=300,bbox_inches='tight')
        plt.close(fig)
    d=read('d006_relative_conductivity');fig,ax=plt.subplots(figsize=(6,4))
    for name,g in d.groupby('series'):ax.plot(g.x,g.kr,'o-',label=name,ms=3)
    ax.set(xlabel='Undercooling relative to 0 °C (K)',ylabel='Reported relative hydraulic conductivity',yscale='log');ax.legend(fontsize=7);save(fig,'Fig01_hydraulic_observations')
    d=read('d006_summary');fig,ax=plt.subplots(figsize=(6,4));q=d.pivot(index='model',columns='scheme',values='median');q.plot.bar(ax=ax);ax.set(ylabel='Median series RMSE (log10 kr)',xlabel='');ax.tick_params(axis='x',rotation=20);save(fig,'Fig02_hydraulic_holdout')
    d=read('d007_temperature_summary')
    for prop,g in d.groupby('property'):
        fig,ax=plt.subplots(figsize=(5,3.6));ax.errorbar(g.T_C,g['mean'],yerr=g['std'],fmt='o-',capsize=3);ax.set(xlabel='Temperature (°C)',ylabel=prop.capitalize()+' (reported units)');save(fig,'Fig03_conductivity' if prop=='thermal conductivity' else 'Fig04_heat_capacity')
    d=read('d011_sfcc_observations')
    for soil,g in d.groupby('soil'):
        fig,ax=plt.subplots(figsize=(6,4))
        for (salt,c),h in g.groupby(['salt','concentration_label']):
            if c==0 and salt!='NaCl':continue
            ax.plot(h.T_C,h.water_reported,marker='.',ms=3,label=f'{salt} {c:g}' if c else 'Salt-free control')
        ax.set(xlabel='Temperature (°C)',ylabel='Unfrozen water (reported units)');ax.legend(fontsize=6,ncol=2);save(fig,'Fig05_salt_'+soil)
    d=read('d001_latent_closure');fig,ax=plt.subplots(figsize=(5,3.6));ax.hist(d.latent_J_per_reference_m3/1e6,bins=20);ax.set(xlabel='Latent energy over observed support (MJ/reference m³)',ylabel='Curve count');save(fig,'Fig06_latent_energy')
if __name__=='__main__':main()
