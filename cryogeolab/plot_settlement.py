"""Standalone plots generated from archived v0.4.0 CSV results."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

def plot(results,out):
    out.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':True,'axes.spines.right':True})
    def save(fig,name):
        fig.tight_layout();fig.savefig(out/(name+'.png'),dpi=300);fig.savefig(out/(name+'.svg'));plt.close(fig)
    s=pd.read_csv(results/'stage_summary.csv');s=s[s.cohort=='primary']; models=['linear','log','log1p','sqrt']; labels=['Linear','Semilog','Shifted log','Square root']; x=np.arange(4)
    for split,title in [('interior','Interior holdout'),('high_load','High-load holdout'),('low_load','Low-load holdout')]:
        fig,ax=plt.subplots(figsize=(5.8,3.7));v=s[s.split==split].set_index('model').loc[models];ax.bar(x,v.median_test_mae);ax.set_xticks(x,labels,rotation=12);ax.set_ylabel('Median absolute error (percentage points)');ax.set_title(title);ax.set_ylim(bottom=0);save(fig,'Stage_'+split)
    t=pd.read_csv(results/'transfer_summary.csv');t=t[t.scope=='all'];models=['mean','pressure_only','water_density','index_properties'];labels=['Mean','Pressure','Water + density','Index properties'];
    for group,title in [('source_id','Leave-one-report-out'),('prim_source','Leave-one-campaign-out')]:
        fig,ax=plt.subplots(figsize=(6.2,3.7));v=t[t.grouping==group].set_index('model').loc[models];ax.bar(x,v.mean_test_mae);ax.set_xticks(x,labels,rotation=15);ax.set_ylabel('Mean specimen MAE (percentage points)');ax.set_title(title);ax.set_ylim(bottom=0);save(fig,'Transfer_'+group)
    d=pd.read_csv(results/'match_stage_pairs.csv');fig,ax=plt.subplots(figsize=(4.5,4.2));ax.scatter(d.d002_strain_pct,d.d003_strain_pct,s=13,alpha=.5);lims=[min(0,d[['d002_strain_pct','d003_strain_pct']].min().min()),max(d[['d002_strain_pct','d003_strain_pct']].max().max(),1)];ax.plot(lims,lims,'k--',lw=1);ax.set(xlabel='D002 strain (%)',ylabel='D003 strain (%)',xlim=lims,ylim=lims);ax.set_aspect('equal');save(fig,'Overlap_stage_pairs')
    h=pd.read_csv(results/'hydraulic_long.csv');
    for var,unit in [('k','m/s'),('cv','m²/s')]:
        fig,ax=plt.subplots(figsize=(5.2,3.7));d=h[h.variable==var];v=d.groupby('record_id').value.median();ax.hist(np.log10(v),bins=15,edgecolor='black');ax.set(xlabel=f'log10 specimen median {var} ({unit})',ylabel='D003 records');save(fig,'Hydraulic_'+var)

def main():
    p=argparse.ArgumentParser();p.add_argument('--results',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();plot(a.results,a.out)
if __name__=='__main__':main()
