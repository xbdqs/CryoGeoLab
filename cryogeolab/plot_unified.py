"""Independent plots from v0933 result tables; each plot is PNG + SVG."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from .unified1d import UnifiedSoil

def run(out):
    p=Path(out); d=p/'figures';d.mkdir(exist_ok=True);h=pd.read_csv(p/'unified_history.csv');s=pd.read_csv(p/'unified_scores.csv');a=pd.read_csv(p/'unified_profiles.csv');m=pd.read_csv(p/'mri_predictions.csv');u=pd.read_csv(p/'mri_uptake.csv');v=pd.read_csv(p/'mri_heave.csv')
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':True,'axes.spines.right':True,'savefig.dpi':200,'svg.fonttype':'none'})
    def new():return plt.subplots(figsize=(6.4,4.1),layout='constrained')
    def save(fig,ax,name,x,y,legend=True):
        ax.set(xlabel=x,ylabel=y);ax.grid(alpha=.2)
        if legend:ax.legend(frameon=False,fontsize=8)
        for ext in ('png','svg'):fig.savefig(d/f'{name}.{ext}')
        plt.close(fig)
    fig,ax=new();q=-np.geomspace(100,1e6,500);b=UnifiedSoil();ax.semilogx(-q/1000,b.saturation(q),label='30 kPa scale');ax.semilogx(-q/1000,UnifiedSoil(suction_scale=1e5).saturation(q),label='100 kPa scale');ax.axvline(5,ls=':',color='.4');save(fig,ax,'Fig01_retention','Suction (kPa)','Condensed-phase pore occupancy')
    fig,ax=new()
    for n in [10,20]:
        k=f'warm_dry_wet_{n}';z=a[a.case==k].groupby('time_s').S.mean();ax.plot(z.index/60,z,label=f'{n} cells',marker='o')
    ax.axvline(60,ls=':',color='.4');save(fig,ax,'Fig02_dry_wet','Time (min)','Mean pore occupancy')
    fig,ax=new()
    for k,lab in [('cold0.5_open_20_dt60','−0.5 °C, open'),('cold1_open_20_dt60','−1 °C, open'),('cold3_open_20_dt60','−3 °C, open'),('cold3_closed_20_dt60','−3 °C, sealed')]:
        z=h[h.case==k];ax.plot(z.time_s/60,z.heave_mm,marker='o',label=lab)
    save(fig,ax,'Fig03_freeze_heave','Time (min)','Height change (mm)')
    fig,ax=new()
    for k,lab in [('cold3_open_20_dt60','20 cells'),('cold3_open_40_dt30','40 cells'),('cold3_open_80_dt15','80 cells')]:
        z=a[(a.case==k)&(a.time_s==3600)];ax.plot(z.S,z.depth_m*1000,label=lab)
    ax.invert_yaxis();save(fig,ax,'Fig04_saturation_refinement','Condensed-phase pore occupancy','Current depth (mm)')
    fig,ax=new();z=h[h.case=='cold3_open_20_dt60_cycle'];ax.plot(z.time_s/60,z.heave_mm,marker='o',label='Height change');ax.axvline(60,ls=':',color='.4');save(fig,ax,'Fig05_freeze_thaw','Time (min)','Height change (mm)')
    if not m.empty:
        labels={'mri_base':'Base','mri_fine':'40 cells','mri_warm_initial':'Warm initialization','mri_stiff':'100 MPa','mri_no_shift':'No pressure shift','mri_wide_retention':'100 kPa retention'}
        for zz in [20,40,60,80]:
            for field,yl in [('temperature_C','Temperature (°C)'),('theta_pct','Liquid water (vol. %)')]:
                fig,ax=new();b=m[(m.case=='mri_base')&(m.elevation_mm==zz)];ax.plot(b.time_min,b['obs_'+field],color='black',lw=1.6,label='Observed')
                for k in ['mri_base','mri_fine','mri_warm_initial','mri_stiff','mri_no_shift','mri_wide_retention']:
                    z=m[(m.case==k)&(m.elevation_mm==zz)]
                    if len(z):ax.plot(z.time_min,z['pred_'+field],lw=1,label=labels[k])
                ax.axvline(600,color='.5',ls=':');save(fig,ax,f'Fig_MRI_{field}_{zz:02d}mm','Time (min)',yl)
        for table,stem,y in [(v,'Fig06_mri_heave','Height change (mm)'),(u,'Fig07_mri_uptake','Net water uptake (mm equivalent)')]:
            fig,ax=new();b=table[table.case=='mri_base'];ax.plot(b.time_min,b.observed_mm,'ko-',ms=3,lw=1.3,label='Observed')
            if 'empirical_baseline_mm' in b:ax.plot(b.time_min,b.empirical_baseline_mm,ls='--',color='.4',label='Test 3 empirical transfer')
            for k,lab in labels.items():
                z=table[table.case==k];
                if len(z):ax.plot(z.time_min,z.predicted_mm,label=lab,lw=1)
            ax.axhline(0,ls=':',color='.5');save(fig,ax,stem,'Time (min)',y)
        front=p/'mri_front_diagnostics.csv'
        if front.exists():
            f=pd.read_csv(front); b=f[f.case=='mri_base']
            for x,yl in [('thermal','Thermal front elevation (mm)'),('theta20','20% liquid-water front elevation (mm)')]:
                fig,ax=new();obscol='obs_thermal_elev_mm' if x=='thermal' else 'obs_mri20_elev_mm';ax.plot(b.time_min,b[obscol],color='black',lw=1.6,label='Observed')
                for k in ('mri_base','mri_fine','mri_warm_initial'):
                    z=f[f.case==k]
                    if len(z):ax.plot(z.time_min,z['pred_'+x+'_elev_mm'],label=labels[k],lw=1)
                save(fig,ax,'Fig08_front_'+x,'Time (min)',yl)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);run(p.parse_args().out)
