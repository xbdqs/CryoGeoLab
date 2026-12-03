"""Independent figures; input is only saved CSV output."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def main(out):
    out=Path(out);f=out/'figures';f.mkdir(exist_ok=True)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':True,'axes.spines.right':True,'svg.fonttype':'none','figure.dpi':150})
    def save(fig,name):
        fig.tight_layout();fig.savefig(f/(name+'.png'),dpi=250);fig.savefig(f/(name+'.svg'));plt.close(fig)
    a=pd.read_csv(out/'open_scores.csv');p=pd.read_csv(out/'open_profiles.csv');b=pd.read_csv(out/'interfrost_scores.csv');bp=pd.read_csv(out/'interfrost_profiles.csv')
    for var,label in [('w','Total water content (m³/m³)'),('T_C','Temperature (°C)'),('ice_equiv','Water-equivalent ice content (m³/m³)')]:
        fig,ax=plt.subplots(figsize=(5.6,4));d=p[(p.cells==40)&(p.time_s==7200)];
        for m,g in d.groupby('mode',sort=False):ax.plot(g[var],g.z_m*1000,label=m)
        ax.invert_yaxis();ax.set(xlabel=label,ylabel='Depth (mm)');ax.legend(fontsize=8);save(fig,'Fig_open_'+var)
    d=a[a.cells==40];fig,ax=plt.subplots(figsize=(6,3.6));ax.bar(d['mode'],d.water_boundary_m*1000);ax.axhline(0,color='black',lw=.6);ax.set(ylabel='Net boundary water gain (mm)');ax.tick_params(axis='x',rotation=20);save(fig,'Fig_open_water_budget')
    for tm in [-.1,-1.,-4.]:
        fig,ax=plt.subplots(figsize=(5.6,3.8));d=bp[(bp.case=='T1')&(bp.parameter==tm)&(bp.time_s==172800)&(bp.cells==600)];ax.plot(d.z_m,d.reference_C,color='black',ls='--',label='Similarity solution');ax.plot(d.z_m,d.T_C,label='FVM, 0.01 m');ax.set(xlabel='Depth (m)',ylabel='Temperature (°C)',xlim=(0,1.8));ax.legend();save(fig,'Fig_T1_'+str(abs(tm)).replace('.','p'))
    fig,ax=plt.subplots(figsize=(5.6,3.8));d=b[b.case=='TH1'];
    for v,g in d.groupby('parameter'):
        g=g[g.cells==400];ax.plot(g.time_s/86400,g.reference_m*1000,ls='--',label=f'{v:g} m/yr reference');ax.plot(g.time_s/86400,g.thaw_equivalent_m*1000,marker='o',ms=3,label=f'{v:g} m/yr FVM')
    ax.set(xlabel='Time (days)',ylabel='Thaw depth / equivalent (mm)');ax.legend(fontsize=8);save(fig,'Fig_TH1_thaw')
    hp=pd.read_csv(out/'hydrostatic_profiles.csv');hs=pd.read_csv(out/'hydrostatic_scores.csv')
    fig,ax=plt.subplots(figsize=(5.6,4));d=hp[hp.time_s==7200]
    for m,g in d.groupby('mode',sort=False):ax.plot(g.w-g.w_initial,g.z_m*1000,label=m)
    ax.invert_yaxis();ax.set(xlabel='Change in total water content (m³/m³)',ylabel='Depth (mm)');ax.legend(fontsize=8);save(fig,'Fig_hydrostatic_water_change')
    fig,ax=plt.subplots(figsize=(5.6,3.6));ax.bar(hs['mode'],hs.water_boundary_m*1000);ax.set(ylabel='Net boundary water gain (mm)');ax.axhline(0,color='black',lw=.6);save(fig,'Fig_hydrostatic_budget')
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--out',required=True);v=a.parse_args();main(v.out)
