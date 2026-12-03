"""Independent, reproducible PNG/SVG scientific figures from v070 CSVs."""
from pathlib import Path
import argparse
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

def main(results,out):
    results=Path(results);out=Path(out);out.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':True,'axes.spines.right':True,'svg.hashsalt':'cryogeolab-v070','figure.dpi':160})
    def save(fig,name):
        fig.tight_layout();fig.savefig(out/(name+'.png'),dpi=250);fig.savefig(out/(name+'.svg'),metadata={'Date':None});plt.close(fig)
    a=pd.read_csv(results/'analytical_scores.csv');p=pd.read_csv(results/'analytical_profiles.csv')
    for case,name in [('linear_sine','Fig01_linear_convergence'),('stefan_melting','Fig02_stefan_profiles')]:
        fig,ax=plt.subplots(figsize=(5.8,3.7))
        if case=='linear_sine':
            g=a[a.case==case];ax.loglog(g.cells,g.rmse_C,'o-',label='Joint space–time refinement');ax.set_xticks(g.cells,labels=g.cells.astype(str));ax.set_xlabel('Number of cells');ax.set_ylabel('Temperature RMSE (°C)');ax.legend(frameon=False)
        else:
            g=p[p.case==case];h=g[g.cells==g.cells.max()];ax.plot(h.depth_m,h.exact_C,'k--',lw=1.8,label='Analytical');
            for n,k in g.groupby('cells'):ax.plot(k.depth_m,k.temperature_C,label=f'{n} cells',lw=1.4)
            ax.set_xlim(0,.5);ax.set_xlabel('Depth (m)');ax.set_ylabel('Temperature (°C)');ax.legend(frameon=False)
        save(fig,name)
    fig,ax=plt.subplots(figsize=(5.8,3.7));g=a[a.case=='stefan_melting'];ax.plot(g.cells,g.front_m*1000,'o-',label='Numerical');ax.axhline(g.exact_front_m.iloc[0]*1000,color='0.3',ls='--',label='Analytical');ax.set_xticks(g.cells);ax.set_xlabel('Number of cells');ax.set_ylabel('Melting front (mm)');ax.legend(frameon=False);save(fig,'Fig03_stefan_front')
    s=pd.read_csv(results/'field_scores.csv');w=s.pivot(index='site',columns='model',values='rmse_C');fig,ax=plt.subplots(figsize=(7.3,4.2));x=np.arange(len(w));labels={'linear_depth':'Linear depth','heat_constant':'Heat conduction','heat_phase':'Phase-change heat'}
    for i,m in enumerate(labels):ax.bar(x+(i-1)*.25,w[m],.24,label=labels[m]);
    ax.set_xticks(x,w.index,rotation=25,ha='right');ax.set_ylabel('Held-out daily RMSE (°C)');ax.legend(frameon=False);save(fig,'Fig04_field_rmse')
    p=pd.read_csv(results/'field_predictions.csv');site=sorted(p.site.unique())[0];g=p[p.site==site];fig,ax=plt.subplots(figsize=(7.3,3.9));h=g[g.model=='linear_depth'];ax.plot(pd.to_datetime(h.date),h.observed_C,'k-',lw=1.5,label='Observed interior');
    for m,k in g.groupby('model'):ax.plot(pd.to_datetime(k.date),k.predicted_C,lw=1.1,label=labels[m]);
    ax.set_ylabel('Temperature (°C)');ax.set_xlabel('Date');ax.set_title(site);ax.legend(frameon=False,ncol=2);save(fig,'Fig05_field_example')
    p=pd.read_csv(results/'sfcc_scenario_profiles.csv');fig,ax=plt.subplots(figsize=(5.8,3.7));
    for cid,g in p.groupby('curve_id'):ax.plot(g.depth_m,g.temperature_C,label=f'D001 curve {cid}');
    ax.set_xlabel('Depth (m)');ax.set_ylabel('Temperature after 48 h (°C)');ax.legend(frameon=False);save(fig,'Fig06_sfcc_shape_sensitivity')
    r=pd.read_csv(results/'field_refinement.csv');fig,ax=plt.subplots(figsize=(5.8,3.7));
    for m,g in r.groupby('model'):ax.scatter(g.base_rmse_C,g.refined_rmse_C,label=labels[m]);
    lo=0;hi=max(r.base_rmse_C.max(),r.refined_rmse_C.max())*1.04;ax.plot([lo,hi],[lo,hi],'k--',lw=1);ax.set_xlabel('Base-grid RMSE (°C)');ax.set_ylabel('Refined-grid RMSE (°C)');ax.legend(frameon=False);save(fig,'Fig07_field_refinement')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--results',required=True);p.add_argument('--out',required=True);a=p.parse_args();main(a.results,a.out)
