"""Independent plotting from CSV outputs (no raw data required)."""
import argparse
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def main():
    p=argparse.ArgumentParser();p.add_argument('--results',required=True,type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    r=pd.read_csv(a.results/'d001_benchmark_summary.csv');fits=pd.read_csv(a.results/'d001_benchmark_fits.csv')
    for scheme,g in r.groupby('scheme'):
        g=g.sort_values('median_rmse');fig,ax=plt.subplots(figsize=(6.8,4.2),layout='constrained');ax.barh(g.model,g.median_rmse);ax.invert_yaxis();ax.set_xlabel('Median curve-level test RMSE (volumetric water content)');ax.set_title(f'{scheme.replace("_"," ").title()} holdout | common curves: {g.n_curves.iloc[0]}');ax.grid(axis='x',alpha=.25);fig.savefig(a.out/f'RMSE_{scheme}.png',dpi=300);fig.savefig(a.out/f'RMSE_{scheme}.pdf');plt.close(fig)
    d=pd.read_csv(a.results/'d012_points.csv');fig,ax=plt.subplots(figsize=(7,4.5),layout='constrained')
    for (role,cid),g in d.groupby(['role','curve_id']):
        q=g[g.in_window];ax.plot(-q.temperature_C,q.unfrozen_saturation,marker='.' if role.startswith('reference') else None,linestyle='none' if role.startswith('reference') else '-',color='tab:blue' if role.startswith('reference') else 'tab:orange',alpha=.55,linewidth=.8,label=role if role not in ax.get_legend_handles_labels()[1] else '_nolegend_')
    ax.set_xscale('log');ax.set_xlabel('Undercooling (K)');ax.set_ylabel('Reported unfrozen saturation');ax.legend(fontsize=8);fig.savefig(a.out/'D012_provenance_audit.png',dpi=300);fig.savefig(a.out/'D012_provenance_audit.pdf');plt.close(fig)
if __name__=='__main__':main()
