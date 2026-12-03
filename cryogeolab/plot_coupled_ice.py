from pathlib import Path
import argparse
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

def run(out):
    out=Path(out);dst=out/'figures';dst.mkdir(exist_ok=True);plt.rcParams.update({'font.size':11,'axes.spines.top':True,'axes.spines.right':True,'svg.fonttype':'none','figure.dpi':140})
    def save(fig,name):
        for ext in ['png','svg']:fig.savefig(dst/(name+'.'+ext),bbox_inches='tight',dpi=250)
        plt.close(fig)
    def figxy(xlabel,ylabel):
        fig,ax=plt.subplots(figsize=(7,4.3),layout='constrained');ax.set(xlabel=xlabel,ylabel=ylabel);return fig,ax
    c=pd.read_csv(out/'control_scores.csv').set_index('case');h=pd.read_csv(out/'history.csv');score=pd.read_csv(out/'mri_scores.csv');rank=pd.read_csv(out/'early_ranking.csv');pr=pd.read_csv(out/'mri_predictions.csv');hv=pd.read_csv(out/'mri_heave.csv');up=pd.read_csv(out/'mri_uptake.csv');warm=pd.read_csv(out/'mri_warm_decline.csv');v=pd.read_csv(out/'observation_volume_bounds.csv')
    order=['control_base','control_cross','control_sp','control_both','control_both_sealed'];labels=['Base','Cross-flow','SP','Both','Both sealed']
    for k,label,name in [('net_water_kg_m2','Net water uptake (mm)','Fig01_control_uptake'),('heave_mm','Height change (mm)','Fig02_control_heave')]:
        fig,ax=figxy('Mechanism',label);ax.bar(labels,c.loc[order,k],color='#4878a8');ax.axhline(0,c='k',lw=.7);save(fig,name)
    s=h[h.case=='control_both_cycle'];fig,ax=figxy('Time (min)','Ice-equivalent thickness (mm)');ax.plot(s.time_s/60,s.matrix_ice_kg_m2,'o-',label='Matrix ice');ax.plot(s.time_s/60,s.lens_kg_m2,'s-',label='Segregated ice');ax.axvline(60,ls='--',c='.5');ax.legend();save(fig,'Fig03_cycle_ice')
    cases=['mri_base',str(rank.iloc[0].case),'mri_both_stiff','mri_both_strong'];cases=list(dict.fromkeys(cases));labels={k:k.replace('mri_','').replace('_',' ') for k in cases}
    for df,yname,ylabel,fn in [(hv,'observed_mm','Height change (mm)','Fig04_mri_heave'),(up,'observed_mm','Net water uptake (mm)','Fig05_mri_uptake')]:
        fig,ax=figxy('Time (min)',ylabel);obs=df[df.case=='mri_base'];ax.plot(obs.time_min,obs[yname],'k.' if df is up else 'k-',label='Observed');
        if df is hv:ax.plot(obs.time_min,obs.empirical_baseline_mm,ls=':',c='.4',label='Empirical transfer')
        for case in cases:
            x=df[df.case==case];ax.plot(x.time_min,x.predicted_mm,label=labels[case]);
        ax.axvline(600,ls='--',c='.5',lw=.8);ax.legend(fontsize=8);save(fig,fn)
    fig,ax=figxy('Early-window normalized joint RMSE','Candidate');r=rank.iloc[::-1];ax.barh(r.case.str.replace('mri_','',regex=False),r.objective,color=['#4878a8' if f else '#b27a49' for f in r.full_run_completed]);save(fig,'Fig06_early_ranking')
    for z in [20,60]:
        fig,ax=figxy('Time (min)','Liquid water content (%)');a=pr[(pr.case=='mri_base')&(pr.elevation_mm==z)];ax.plot(a.time_min,a.obs_theta_pct,'k-',label='Observed');
        for case in cases:
            a=pr[(pr.case==case)&(pr.elevation_mm==z)];ax.plot(a.time_min,a.pred_theta_pct,label=labels[case]);
        ax.axvline(600,ls='--',c='.5',lw=.8);ax.legend(fontsize=8);save(fig,f'Fig07_theta_{z}mm')
    fig,ax=figxy('Time (min)','Heave minus uptake (mm)');
    for test,a in v.groupby('test'):ax.plot(a.time_min,a.heave_minus_uptake_mm,'o-',label=f'Test {test}')
    ax.axhline(0,c='k',lw=.7);ax.legend();save(fig,'Fig08_observation_volume')
    fig,ax=figxy('Elevation (mm)','Warm-region liquid water decrease (percentage points)');a=warm[warm.case=='mri_base'];ax.plot(a.elevation_mm,a.obs_decline_pp,'ko-',label='Observed (base joint window)');
    for case in cases:
        a=warm[warm.case==case];ax.plot(a.elevation_mm,a.pred_decline_pp,'o-',label=labels[case]);
    ax.legend(fontsize=8);save(fig,'Fig09_warm_decline')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);run(p.parse_args().out)
