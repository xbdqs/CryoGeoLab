"""Independent figures for completed portions of fixed-schedule audit."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def main(results):
    root=Path(results);out=root/'figures';out.mkdir(exist_ok=True);plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'savefig.dpi':300})
    def save(fig,name):
        for ext in ('png','svg'):fig.savefig(out/f'{name}.{ext}',bbox_inches='tight')
        plt.close(fig)
    data=pd.read_csv(root/'repair_comparison.csv');fig,ax=plt.subplots(figsize=(6.2,4))
    for tag,g in data.groupby('comparison'):
        if len(g):ax.semilogy(g.time_s/3600,np.maximum(g.w_max_abs,1e-16),marker='o',label=tag.replace('_',' '))
    if not data.empty:ax.legend(fontsize=7,frameon=False)
    ax.set(xlabel='Elapsed time (h)',ylabel='Maximum total water difference (m³/m³)');save(fig,'Fig01_replay_water_difference')
    for col,name,ylabel in [('max_residual','Fig02_scaled_residual','Scaled residual'),('upper_water_change_mm','Fig03_water_gain','Upper-half water gain (mm)')]:
        fig,ax=plt.subplots(figsize=(6.2,4));count=0
        for file in sorted(root.glob('tol*_trace.csv')):
            d=pd.read_csv(file)
            if d.empty:continue
            count+=1;ax.plot(d.time_s/3600,d[col],label=file.stem.replace('_trace','').replace('_',' '))
        if not count:plt.close(fig);continue
        if col=='max_residual':ax.set_yscale('log')
        ax.set(xlabel='Elapsed time (h)',ylabel=ylabel);ax.legend(frameon=False,fontsize=8);save(fig,name)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--results',required=True);a=p.parse_args();main(a.results)
