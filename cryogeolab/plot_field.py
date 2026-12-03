"""Independent plots from the field benchmark CSV files."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def main(results,out):
    r=Path(results); out=Path(out); out.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':True,'axes.spines.right':True,'svg.fonttype':'none','savefig.dpi':300})
    labels={'D008':'Tibet-Obs (regional)','D009':'Alaska','D010':'Canada'}
    colors={'D008':'#3378a5','D009':'#cb7737','D010':'#398473'}
    def save(fig,name):
        for ext in ('png','svg'): fig.savefig(out/f'{name}.{ext}',bbox_inches='tight')
        plt.close(fig)
    p=pd.read_csv(r/'physical_pair_candidates.csv'); allp=pd.read_csv(r/'depth_pair_harmonics.csv'); scores=pd.read_csv(r/'forward_summary.csv'); monthly=pd.read_csv(r/'monthly_observations.csv'); snow=pd.read_csv(r/'alaska_snow_air_surface.csv'); fs=pd.read_csv(r/'forward_site_scores.csv')
    fig,ax=plt.subplots(figsize=(6,4),layout='constrained')
    for ds,g in p.groupby('dataset'):
        ax.scatter(g.alpha_amplitude_m2_s,g.alpha_phase_m2_s,s=12,alpha=.4,label=labels[ds],color=colors[ds],edgecolors='none')
    if len(p):
        v=p[['alpha_amplitude_m2_s','alpha_phase_m2_s']].to_numpy(); lo=np.nanmin(v); hi=np.nanmax(v); ax.plot([lo,hi],[lo,hi],'k--',lw=1,label='1:1')
    ax.set(xscale='log',yscale='log',xlabel=r'Amplitude-based apparent diffusivity (m$^2$ s$^{-1}$)',ylabel=r'Phase-based apparent diffusivity (m$^2$ s$^{-1}$)'); ax.legend(); save(fig,'Fig01_diffusivity_agreement')
    fig,ax=plt.subplots(figsize=(6,4),layout='constrained')
    for ds,g in p.groupby('dataset'):
        v=np.sort(g.log10_alpha_ratio); ax.step(v,np.arange(1,len(v)+1)/len(v),where='post',label=labels[ds],color=colors[ds])
    ax.axvline(0,color='k',ls='--',lw=1); ax.axvline(np.log10(2),color='gray',ls=':',lw=1); ax.axvline(-np.log10(2),color='gray',ls=':',lw=1); ax.set(xlabel=r'log$_{10}$ (amplitude / phase diffusivity)',ylabel='Empirical cumulative probability'); ax.legend(); save(fig,'Fig02_diffusivity_ratio')
    fig,ax=plt.subplots(figsize=(6,4),layout='constrained'); names=['deep_climatology','shallow_offset','harmonic_transfer']; xp=np.arange(3)
    for i,ds in enumerate(labels):
        a=scores[scores.dataset==ds].set_index('model').reindex(names); ax.bar(xp+(i-1)*.24,a.site_equal_rmse_C,width=.24,label=labels[ds],color=colors[ds])
    ax.set_xticks(xp,['Deep climatology','Shallow offset','Harmonic transfer']); ax.set_ylabel('Site-equal mean RMSE (°C)'); ax.legend(); save(fig,'Fig03_forward_year_rmse')
    fig,ax=plt.subplots(figsize=(6,4),layout='constrained')
    for ds,g in fs.groupby('dataset'):
        w=g.pivot(index='site',columns='model',values='rmse_C'); v=np.sort((w.harmonic_transfer-w.deep_climatology).dropna()); ax.step(v,np.arange(1,len(v)+1)/len(v),where='post',label=labels[ds],color=colors[ds])
    ax.axvline(0,color='k',ls='--',lw=1); ax.set(xlabel='Harmonic transfer minus climatology RMSE (°C)',ylabel='Empirical cumulative probability'); ax.legend(); save(fig,'Fig04_site_paired_errors')
    for site,g in monthly[(monthly.dataset=='D008')&monthly.accepted].groupby('site'):
        for var,h in g.groupby('variable'):
            fig,ax=plt.subplots(figsize=(8,3.5),layout='constrained')
            for depth,v in h.groupby('depth_m'):
                d=pd.to_datetime(dict(year=v.year,month=v.month,day=1)); q=pd.Series(v.value.to_numpy(),index=d).asfreq('MS'); ax.plot(q.index,q,label=f'{depth:g} m',lw=1)
            ax.set(ylabel='Soil temperature (°C)' if var=='temperature' else r'Soil moisture (m$^3$ m$^{-3}$)',xlabel='Year',title=site+' regional series'); ax.legend(ncol=2); save(fig,f'Fig05_{site}_{var}')
    fig,ax=plt.subplots(figsize=(6,4),layout='constrained'); s=snow[snow.cold_air]; ax.scatter(s.Snod,s.surface_air_difference_C,s=10,alpha=.25,edgecolors='none',color='#3378a5'); ax.set(xlabel='Snow depth (m)',ylabel='Surface minus air temperature (°C)'); save(fig,'Fig06_alaska_snow_offset')

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--results',required=True); p.add_argument('--out',required=True); a=p.parse_args(); main(a.results,a.out)
