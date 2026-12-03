import argparse
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

def main(out):
    o=Path(out);f=o/'figures';f.mkdir(exist_ok=True);h=pd.read_csv(o/'multiphase_history.csv');p=pd.read_csv(o/'multiphase_profiles.csv');a=pd.read_csv(o/'fringe_analytic.csv');s=pd.read_csv(o/'saturated_cell.csv');plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'svg.fonttype':'none'})
    def save(fig,name):
        fig.tight_layout();fig.savefig(f/(name+'.png'),dpi=220);fig.savefig(f/(name+'.svg'));plt.close(fig)
    for name,y,label in [('Fig01_height','height_change_mm','Height change (mm)'),('Fig02_ice','segregated_mm','Segregated ice (mm water equivalent)'),('Fig03_plastic','permanent_shortening_mm','Permanent shortening (mm)')]:
        fig,ax=plt.subplots(figsize=(6.5,4));
        for c,g in h.groupby('case',sort=False):ax.plot(g.time_s/60,g[y],'-o',ms=3,label=c)
        ax.axvline(30,ls='--',color='.5');ax.set(xlabel='Time (min)',ylabel=label);ax.legend(frameon=False,fontsize=8);save(fig,name)
    fig,ax=plt.subplots(figsize=(5.3,4));g=a.groupby('cells')[['midpoint_rel_error','integrated_rel_error']].max();ax.loglog(g.index,g.midpoint_rel_error,'-o',label='Midpoint');ax.loglog(g.index,np.maximum(g.integrated_rel_error,1e-17),'-s',label='Piecewise integral');ax.set(xlabel='Cells',ylabel='Maximum relative integration error');ax.legend(frameon=False);save(fig,'Fig04_fringe_integral')
    fig,ax=plt.subplots(figsize=(5.2,5));
    for c,g in p[p.time_s.eq(1800)].groupby('case',sort=False):ax.plot(g.segregated_ref,g.X_m*1000,'-o',ms=2,label=c)
    ax.invert_yaxis();ax.set(xlabel='Segregated ice (reference water fraction)',ylabel='Reference depth (mm)');ax.legend(frameon=False,fontsize=8);save(fig,'Fig05_ice_profile')
    fig,ax=plt.subplots(figsize=(5.8,4));g=s[s.T_C.eq(-.5)];
    for (r,M),v in g.groupby(['rigid','modulus_pa']):
        label='Rigid' if r else f'{M/1e6:g} MPa';ok=v.linear_compressibility_valid&v.small_strain_valid&~v.negative_absolute_water_pressure;ax.plot(v.ice_mass_fraction,v.pw_pa/1e6,'-o',label=label);ax.scatter(v.loc[~ok,'ice_mass_fraction'],v.loc[~ok,'pw_pa']/1e6,marker='x',color='k',zorder=4)
    ax.set(xlabel='Prescribed ice mass fraction',ylabel='Liquid pressure (MPa, gauge)',yscale='symlog',ylim=None);ax.legend(frameon=False);save(fig,'Fig06_saturated_pressure')
    fig,ax=plt.subplots(figsize=(5.4,4));g=h[h.case.eq('collapse20')];ax.plot(g.time_s/60,g.pore_shortening_mm,'-o',label='Pore ice');ax.plot(g.time_s/60,g.lens_shortening_mm,'-s',label='Segregated ice');ax.plot(g.time_s/60,g.permanent_shortening_mm,'--',label='Total');ax.set(xlabel='Time (min)',ylabel='Permanent shortening (mm)');ax.legend(frameon=False);save(fig,'Fig07_collapse_partition')
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--out',required=True);main(a.parse_args().out)
