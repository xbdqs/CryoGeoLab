"""Independent reproduction of v0.3 figures from CSV; each figure is separate."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

def main():
    p=argparse.ArgumentParser();p.add_argument('--results',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    def save(fig,name):
        for ext in ('png','pdf'):fig.savefig(a.out/f'{name}.{ext}',dpi=300,bbox_inches='tight')
        plt.close(fig)
    def style(ax):
        ax.spines[['top','right']].set_visible(False);ax.grid(axis='x',alpha=.2);ax.set_axisbelow(True)
    d=pd.read_csv(a.results/'tail_summary.csv').pivot(index='model',columns='scheme',values='median_rmse').sort_values('warm_tail'); names={'hill_residual':'Hill','vg_constrained':'van Genuchten','kosugi_lognormal':'Kosugi','brooks_corey':'Brooks–Corey','weibull':'Weibull','power_residual':'Power','exponential_residual':'Exponential'}
    fig,ax=plt.subplots(figsize=(6.5,4)); y=np.arange(len(d));ax.barh(y-.19,d.warm_tail,.36,label='Warm tail');ax.barh(y+.19,d.cold_tail,.36,label='Cold tail');ax.set_yticks(y,[names[k] for k in d.index]);ax.invert_yaxis();ax.set_xlabel('Median held-out RMSE (m³ m⁻³)');ax.legend();style(ax);save(fig,'Fig01_tail_rmse')
    d=pd.read_csv(a.results/'transfer_scores.csv'); labels={'raw_count_weighted':'Raw-count weighted','curve_equal':'Equal curves','source_equal':'Equal sources','metadata_source_equal':'Metadata-weighted sources'}; order=['raw_count_weighted','curve_equal','source_equal','metadata_source_equal'];fig,ax=plt.subplots(figsize=(6.5,3.4));ax.boxplot([d.loc[d.method==m,'rmse'] for m in order],vert=False,tick_labels=[labels[m] for m in order],showfliers=True);ax.set_xlabel('Held-out curve RMSE (m³ m⁻³)');style(ax);save(fig,'Fig02_transfer_rmse')
    d=pd.read_csv(a.results/'transfer_paired_bootstrap.csv');fig,ax=plt.subplots(figsize=(6.5,3));y=np.arange(len(d));v=d.mean_paired_delta.to_numpy();ax.errorbar(v,y,xerr=[v-d.ci_low,d.ci_high-v],fmt='o',capsize=4);ax.axvline(0,ls='--',color='.4');ax.set_yticks(y,[labels[m] for m in d.method]);ax.set_xlabel('Paired mean difference in source-median RMSE');style(ax);save(fig,'Fig03_paired_source_differences')
    d=pd.read_csv(a.results/'prototype_diagnostics.csv');d=d[d.status=='ok'];fig,ax=plt.subplots(figsize=(6,3.5));ax.scatter(d.fit_rmse,d.near_max_prediction_spread,s=15,alpha=.65);ax.set_xlabel('Full-curve fit RMSE');ax.set_ylabel('Maximum near-optimal prediction spread');style(ax);save(fig,'Fig04_multistart_spread')
if __name__=='__main__':main()
