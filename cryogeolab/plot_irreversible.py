import argparse
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def main(out):
    out=Path(out);figs=out/'figures';figs.mkdir(exist_ok=True);h=pd.read_csv(out/'irreversible_history.csv');s=pd.read_csv(out/'irreversible_scores.csv');p=pd.read_csv(out/'irreversible_profiles.csv');d=pd.read_csv(out/'d002_slopes.csv');plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':True,'axes.spines.right':True,'svg.fonttype':'none'})
    def save(fig,name):
        fig.tight_layout();fig.savefig(figs/(name+'.png'),dpi=300);fig.savefig(figs/(name+'.svg'));plt.close(fig)
    fig,ax=plt.subplots(figsize=(5.8,3.8));ax.hist(d.slope_pct,bins=22,edgecolor='white');ax.axvline(d.slope_pct.median(),color='k',ls='--',label='Median');ax.set(xlabel='Log-load slope (percentage points)',ylabel='Specimens');ax.legend();save(fig,'Fig01_D002_slope')
    for col,label,name,cases in [('height_change_mm','Height change (mm)','Fig02_height',['reversible','load25','load50','load100','open50','wet50','drain50']),('permanent_shortening_mm','Permanent shortening (mm)','Fig03_permanent',['load25','load50','load100','open50','wet50','drain50']),('ice_mm','Ice water equivalent (mm)','Fig04_repeat_ice',['repeat50']),('permanent_shortening_mm','Permanent shortening (mm)','Fig05_repeat_plastic',['repeat50'])]:
        fig,ax=plt.subplots(figsize=(5.8,3.8));
        for case in cases:
            g=h[h.case==case];ax.plot(g.time_s/60,g[col],marker='o',ms=3,label=case)
        ax.set(xlabel='Time (min)',ylabel=label);ax.legend(fontsize=8);save(fig,name)
    for col,label,name in [('plastic','Irreversible compressive strain','Fig06_plastic_profile'),('porosity','Porosity','Fig07_porosity_profile')]:
        fig,ax=plt.subplots(figsize=(4.4,4.3));
        for case in ['reversible','load50','load100','open50','fine50','drain50']:
            g=p[p.case==case];g=g[g.time_s==g.time_s.max()];ax.plot(g[col],g.X_m*1000,label=case)
        ax.invert_yaxis();ax.set(xlabel=label,ylabel='Reference depth (mm)');ax.legend(fontsize=8);save(fig,name)
    fig,ax=plt.subplots(figsize=(6.2,3.8));g=s[s.status=='ok'];ax.bar(g.case,g.final_permanent_shortening_mm);ax.tick_params(axis='x',rotation=55);ax.set_ylabel('Final permanent shortening (mm)');save(fig,'Fig08_sensitivity')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);a=p.parse_args();main(a.out)
