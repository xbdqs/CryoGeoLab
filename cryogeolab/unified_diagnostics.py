"""Observation-matched diagnostics independent of parameter estimation."""
import argparse,hashlib,json
from pathlib import Path
import pandas as pd
import numpy as np
from .mri_analysis import crossing
from .unified_benchmark import ROOT,rmse

def run(out,observations=ROOT/'results/v0931'):
    out=Path(out);obs=Path(observations);a=pd.read_csv(out/'mri_predictions.csv');source=obs/'test4_front_series.csv';f=pd.read_csv(source).set_index('time_min');fr=[];warm=[];scores=[]
    for (case,time),g in a.groupby(['case','time_min']):
        g=g.sort_values('elevation_mm');z=g.elevation_mm.to_numpy();tt=g.pred_temperature_C.to_numpy();w=g.pred_theta_pct.to_numpy()
        fr.append(dict(case=case,time_min=time,pred_thermal_elev_mm=crossing(z,tt,0.),obs_thermal_elev_mm=f.loc[time,'thermal_elevation_mm'],pred_theta20_elev_mm=crossing(z,w,20.),obs_mri20_elev_mm=f.loc[time,'mri20_elevation_mm']))
    ff=pd.DataFrame(fr);ff.to_csv(out/'mri_front_diagnostics.csv',index=False)
    for case,g in ff.groupby('case'):
        for label,lo,hi in [('early',0,600),('later',600,1700)]:
            x=g[(g.time_min>lo)&(g.time_min<=hi)].dropna();scores.append(dict(case=case,regime=label,n_times=len(x),thermal_front_rmse_mm=rmse(x.pred_thermal_elev_mm,x.obs_thermal_elev_mm),theta20_front_rmse_mm=rmse(x.pred_theta20_elev_mm,x.obs_mri20_elev_mm)))
    for (case,z),g in a.groupby(['case','elevation_mm']):
        if z not in [0,20,40,60,80]:continue
        base=g[g.time_min.between(5,30)].dropna(subset=['obs_theta_pct']);eligible=g[(g.time_min<=1700)&(g.obs_temperature_C>.2)&(g.pred_temperature_C>.2)].dropna(subset=['obs_theta_pct']);
        if base.empty or eligible.empty:continue
        t=eligible.time_min.max();late=eligible[eligible.time_min>=t-30];warm.append(dict(case=case,elevation_mm=z,last_joint_warm_min=t,obs_decline_pp=base.obs_theta_pct.median()-late.obs_theta_pct.median(),pred_decline_pp=base.pred_theta_pct.median()-late.pred_theta_pct.median(),obs_late_temperature_C=late.obs_temperature_C.median(),pred_late_temperature_C=late.pred_temperature_C.median(),n_late=len(late),end_sensor_extrapolation=z==0))
    pd.DataFrame(scores).to_csv(out/'mri_front_scores.csv',index=False);pd.DataFrame(warm).to_csv(out/'mri_joint_warm_decline.csv',index=False)
    (out/'diagnostics_provenance.json').write_text(json.dumps({'source':source.name,'sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'front_comparison':'nominal sensor grid and same crossing definition; not native-cell moving-boundary front','warm_decline':'matched jointly positive-temperature times; bottom water prediction uses nearest cell; descriptive only'},indent=2)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--observations',default=str(ROOT/'results/v0931'));a=p.parse_args();run(a.out,a.observations)
