"""Replot v0.9.3.2 CSVs as independent PNG and SVG figures."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

def run(out):
    out=Path(out);d=out/'figures';d.mkdir(exist_ok=True)
    h=pd.read_csv(out/'saturated_history.csv');p=pd.read_csv(out/'saturated_profiles.csv');w=pd.read_csv(out/'warm_diffusion.csv');s=pd.read_csv(out/'saturated_scores.csv')
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none'})
    def save(fig,name):
        for ext in ('png','svg'):fig.savefig(d/f'{name}.{ext}',dpi=240,bbox_inches='tight')
        plt.close(fig)
    for variable,label,name in [('heave_mm','Height change (mm)','Fig01_cycle_heave'),('net_water_kg_m2','Net water mass (kg m$^{-2}$)','Fig02_cycle_water'),('ice_kg_m2','Ice mass (kg m$^{-2}$)','Fig03_cycle_ice')]:
        fig,ax=plt.subplots(figsize=(5.7,3.5),layout='constrained')
        for case in ('cycle_closed','cycle_open'):
            a=h[h.case==case];ax.plot(a.time_s/60,a[variable],'-o',label=case.replace('cycle_',''),ms=3)
        ax.axvline(60,color='0.5',ls='--',lw=.9);ax.set(xlabel='Time (min)',ylabel=label);ax.legend(frameon=False);save(fig,name)
    for variable,scale,label,name in [('p',1e3,'Liquid pressure (kPa)','Fig04_water_pressure'),('pi',1e3,'Ice pressure (kPa)','Fig05_ice_pressure')]:
        fig,ax=plt.subplots(figsize=(5.2,3.8),layout='constrained')
        for case in ('closed20','closed40','closed80','open40'):
            a=p[(p.case==case)&(p.time_s==3600)];a=a[a.x>0] if variable=='pi' else a
            ax.plot(a[variable]/scale,a.depth_ref_m*1000,'-o',ms=2,label=case)
        ax.invert_yaxis();ax.set(xlabel=label,ylabel='Reference depth (mm)');ax.legend(frameon=False);save(fig,name)
    fig,ax=plt.subplots(figsize=(5.2,3.5),layout='constrained');ax.loglog(w.cells,w.absolute_error,'-o');ax.set(xlabel='Number of cells',ylabel='Absolute error in average degree of consolidation');ax.grid(True,which='both',alpha=.2);save(fig,'Fig06_warm_reference')
    fig,ax=plt.subplots(figsize=(5.2,3.5),layout='constrained');a=s[s.case.isin(['closed20','closed40','closed80','closed40_dt15'])];ax.plot(a.iloc[:3].cells,a.iloc[:3].freeze_heave_mm,'-o',label='Joint space/time refinement');ax.scatter(a.iloc[3].cells,a.iloc[3].freeze_heave_mm,marker='x',s=65,label='40 cells, 15 s');ax.set(xlabel='Number of cells',ylabel='Height increase at 60 min (mm)');ax.legend(frameon=False);save(fig,'Fig07_refinement')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);run(p.parse_args().out)
