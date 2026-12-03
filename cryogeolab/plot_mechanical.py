"""Independent figures from v090 CSV files."""
import argparse,json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

def main(out):
    out=Path(out);figdir=out/'figures';figdir.mkdir(exist_ok=True)
    def save(fig,name):
        fig.tight_layout();fig.savefig(figdir/(name+'.png'),dpi=300);fig.savefig(figdir/(name+'.svg'));plt.close(fig)
    s=pd.read_csv(out/'mechanical_scores.csv');p=pd.read_csv(out/'mechanical_profiles.csv');p=p[(p.time_s==1800)&(p.cells==40)];s=s[s.cells==40]
    fig,ax=plt.subplots(figsize=(7.4,3.7));ax.bar(s['mode'].str.replace('_',' '),s.height_change_mm);ax.tick_params(axis='x',rotation=35);ax.set_ylabel('Height change (mm)');ax.axhline(0,color='k',lw=.6);save(fig,'Fig01_height')
    for v,label,name in [('strain','Axial strain (%)','Fig02_strain'),('porosity','Current porosity','Fig03_porosity'),('T_C','Temperature (°C)','Fig04_temperature'),('W_current','Current water equivalent (m³/m³)','Fig05_water')]:
        fig,ax=plt.subplots(figsize=(5.5,4.3));
        for mode in ['rigid_closed','deform_closed','deform_open','no_eigen_open','loaded_open']:
            g=p[p['mode']==mode];ax.plot(g[v]*(100 if v=='strain' else 1),g.X_m*1000,label=mode.replace('_',' '))
        ax.set_xlabel(label);ax.set_ylabel('Reference depth (mm)');ax.invert_yaxis();ax.legend(fontsize=8);save(fig,name)
    d=pd.read_csv(out/'cycle_scores.csv');fig,ax=plt.subplots(figsize=(5.7,3.7));ax.plot(np.r_[0,d.time_s]/60,np.r_[0,d.height_change_mm],marker='o');ax.axvline(30,color='gray',ls='--');ax.set_xlabel('Elapsed time (min)');ax.set_ylabel('Height change (mm)');save(fig,'Fig06_cycle_height')
    fig,ax=plt.subplots(figsize=(5.7,3.7));ax.plot(np.r_[0,d.time_s]/60,np.r_[0,d.ice_mm],marker='o');ax.axvline(30,color='gray',ls='--');ax.set_xlabel('Elapsed time (min)');ax.set_ylabel('Water-equivalent ice (mm)');save(fig,'Fig07_cycle_ice')
    d=pd.read_csv(out/'consolidation_scores.csv');fig,ax=plt.subplots(figsize=(5.7,3.7));ax.loglog(d.cells,abs(d.error),marker='o');ax.set_xlabel('Cells');ax.set_ylabel('Absolute degree-of-consolidation error');save(fig,'Fig08_consolidation')
    d=pd.read_csv(out/'thaw_law_holdout.csv');fig,ax=plt.subplots(figsize=(4.7,4.5));ax.scatter(d.observed_total_pct,d.predicted_total_pct,s=10,alpha=.55);lim=[min(d.observed_total_pct.min(),d.predicted_total_pct.min()),max(d.observed_total_pct.max(),d.predicted_total_pct.max())];ax.plot(lim,lim,'k--',lw=.8);ax.set_xlabel('Observed final-stage compression (%)');ax.set_ylabel('Predicted final-stage compression (%)');save(fig,'Fig09_thaw_holdout')
    # Independent tabular checks from all reported snapshots, including rigid limit.
    p=pd.read_csv(out/'mechanical_profiles.csv');t=pd.read_csv(out/'mechanical_trace.csv');s=pd.read_csv(out/'mechanical_scores.csv');a=pd.read_csv(out/'thaw_law_holdout.csv');b=pd.read_csv(out/'thaw_interface_check.csv');m=a.merge(b,on='test_id',validate='one_to_one');
    audit=dict(max_phase_volume_error=float(abs(p[['solid','liquid_volume','ice_volume','air']].sum(axis=1)-1).max()),max_solid_reference_volume_error=float(abs(p.J*p.solid-.55).max()),max_water_reference_closure_error=float(abs(p.J*(p.liquid_volume+.917*p.ice_volume)-p.W_ref).max()),min_air=float(p.air.min()),accepted=int(t.accepted.sum()),rejected=int((~t.accepted).sum()),rejection_counts={str(k):int(v) for k,v in t[~t.accepted].reason.value_counts().items()},max_accepted_error=float(t[t.accepted].error_ratio.max()),max_relative_thermal_enthalpy_residual=float(s.relative_energy_residual.max()),thaw_interface_total_max_difference_pp=float(abs(m.predicted_total_pct-m.prediction_pct).max()),thaw_interface_increment_max_difference_pp=float(abs(m.predicted_increment_pp-m.increment_pct).max()),thaw_interface_matched_specimens=len(m))
    (out/'audit_v090.json').write_text(json.dumps(audit,indent=2));print(audit)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--out',required=True);v=a.parse_args();main(v.out)
