"""Independent PNG/SVG figures from archived CSVs."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

def main(out):
    out=Path(out);folder=out/'figures';folder.mkdir(exist_ok=True);h=pd.read_csv(out/'segregation_history.csv');s=pd.read_csv(out/'segregation_scores.csv');p=pd.read_csv(out/'segregation_profiles.csv');a=pd.read_csv(out/'sp_analytic.csv')
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':True,'axes.spines.right':True,'svg.fonttype':'none'})
    def save(fig,name):
        fig.tight_layout();fig.savefig(folder/(name+'.png'),dpi=220);fig.savefig(folder/(name+'.svg'));plt.close(fig)
    cases=['closed_zero','closed_sp','open_sp','open_high'];colors=['#626262','#0072B2','#009E73','#D55E00']
    for name,y,label in [('Fig01_height','height_change_mm','Height change (mm)'),('Fig02_segregated_ice','segregated_mm','Segregated ice, water equivalent (mm)'),('Fig03_pore_ice','pore_ice_mm','Pore ice, water equivalent (mm)'),('Fig04_permanent','permanent_shortening_mm','Permanent shortening (mm)')]:
        fig,ax=plt.subplots(figsize=(6.1,4));
        for c,col in zip(cases,colors):
            g=h[h.case==c];ax.plot(g.time_s/60,g[y],'-o',ms=3,label=c,color=col)
        ax.axvline(30,ls='--',color='.5',lw=.8);ax.set(xlabel='Elapsed time (min)',ylabel=label);ax.legend(frameon=False,fontsize=9);save(fig,name)
    fig,ax=plt.subplots(figsize=(6.1,4));
    for c,col in zip(['open_low','open_sp','open_high'],colors[1:]):
        g=h[h.case==c];ax.plot(g.time_s/60,g.segregated_mm,'-o',ms=3,label=c,color=col)
    ax.axvline(30,ls='--',color='.5');ax.set(xlabel='Elapsed time (min)',ylabel='Segregated ice (mm water equivalent)');ax.legend(frameon=False);save(fig,'Fig05_sp_sensitivity')
    fig,ax=plt.subplots(figsize=(6.1,4));
    for c,col in zip(['open_load25','open_sp','open_load100'],colors[1:]):
        g=h[h.case==c];ax.plot(g.time_s/60,g.segregated_mm,'-o',ms=3,label=c,color=col)
    ax.axvline(30,ls='--',color='.5');ax.set(xlabel='Elapsed time (min)',ylabel='Segregated ice (mm water equivalent)');ax.legend(frameon=False);save(fig,'Fig06_load_sensitivity')
    fig,ax=plt.subplots(figsize=(5,5));
    for c,col in zip(['open_sp','open_fine','open_strict'],colors[1:]):
        g=p[(p.case==c)&(p.time_s==1800)];ax.plot(g.segregated_ref,g.X_m*1000,'-o',ms=2,label=c,color=col)
    ax.invert_yaxis();ax.set(xlabel='Segregated ice (m³ water equivalent / m³ reference)',ylabel='Reference depth (mm)');ax.legend(frameon=False);save(fig,'Fig07_profile')
    fig,ax=plt.subplots(figsize=(5.5,4));ax.loglog(a.cells,a.relative_error,'-o',label='Midpoint quadrature');ax.loglog(a.cells,a.relative_error.iloc[0]*(a.cells.iloc[0]/a.cells)**2,'--',label='Second-order reference');ax.set(xlabel='Cells in prescribed fringe',ylabel='Relative error');ax.legend(frameon=False);save(fig,'Fig08_analytic')
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--out',required=True);main(a.parse_args().out)
