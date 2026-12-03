"""Matched spatial/temporal comparisons on common cell averages (not exact solution)."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

def main(results):
    p=Path(results);s=pd.read_csv(p/'pressure_scores.csv');a=pd.read_csv(p/'pressure_profiles.csv');rows=[]
    cases=[('space',80,450,160,450),('space',160,450,320,450),('space',320,450,640,450),('space',160,225,320,225),('time',160,450,160,225),('time',320,450,320,225)]
    for kind,n1,dt1,n2,dt2 in cases:
        def select(n,dt):return s[(s.scheme=='split_path')&(s.variable=='pressure')&(s.cells==n)&(s.dt_s==dt)]
        b1,b2=select(n1,dt1),select(n2,dt2)
        if len(b1)!=1 or len(b2)!=1:continue
        r1,r2=b1.iloc[0],b2.iloc[0];r=dict(kind=kind,cells_coarse=n1,dt_coarse_s=dt1,cells_fine=n2,dt_fine_s=dt2,status='ok' if r1.status==r2.status=='ok' else 'failed')
        if r['status']=='ok':
            def prof(n,dt):return a[(a.scheme=='split_path')&(a.variable=='pressure')&(a.cells==n)&(a.dt_s==dt)].sort_values('depth_m')
            x,y=prof(n1,dt1),prof(n2,dt2);ratio=n2//n1
            r.update(coarse_gain_mm=r1.upper_water_change_mm,fine_gain_mm=r2.upper_water_change_mm,gain_abs_diff_mm=abs(r1.upper_water_change_mm-r2.upper_water_change_mm),gain_rel_diff_percent=100*abs(r1.upper_water_change_mm-r2.upper_water_change_mm)/abs(r1.upper_water_change_mm))
            for col in ('total_water','temperature_C','liquid_water','ice_equiv'):
                err=x[col].to_numpy()-y[col].to_numpy().reshape(n1,ratio).mean(axis=1);r[col+'_rmse']=float(np.sqrt(np.mean(err**2)));r[col+'_max_abs']=float(np.max(np.abs(err)));r[col+'_max_diff_depth_m']=float(x.depth_m.iloc[np.argmax(np.abs(err))])
        rows.append(r)
    pd.DataFrame(rows).to_csv(p/'pressure_refinement.csv',index=False)
    peaks=[]
    for (n,dt),g in a[(a.scheme=='split_path')&(a.variable=='pressure')].groupby(['cells','dt_s']):
        g=g.sort_values('depth_m');T=g.temperature_C.to_numpy();z=g.depth_m.to_numpy();cross=np.flatnonzero(T[:-1]*T[1:]<0)
        front=float(z[cross[0]]-T[cross[0]]*(z[cross[0]+1]-z[cross[0]])/(T[cross[0]+1]-T[cross[0]])) if len(cross)==1 else np.nan
        peaks.append(dict(cells=n,dt_s=dt,zero_isotherm_m=front,zero_crossings=len(cross),max_total_water=float(g.total_water.max()),peak_water_depth_m=float(g.loc[g.total_water.idxmax(),'depth_m']),max_ice_equiv=float(g.ice_equiv.max()),peak_ice_depth_m=float(g.loc[g.ice_equiv.idxmax(),'depth_m'])))
    pd.DataFrame(peaks).to_csv(p/'pressure_peaks.csv',index=False)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--results',required=True);a=p.parse_args();main(a.results)
