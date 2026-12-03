"""Audit archived profiles and replay actual accepted steps, with no adaptive fallback."""
import argparse,json,zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from .monotone_benchmark import make,faces
from .hydrothermal1d import Boundary

def profile_audit(path,out):
    # A real archived simulation output, not observational data.
    if str(path).endswith('.zip'):
        with zipfile.ZipFile(path) as z:
            with z.open('pressure_profiles.csv') as f:p=pd.read_csv(f)
    else:p=pd.read_csv(path)
    rows=[]
    for n in (80,160,320,640):
        x=p[(p.scheme=='split_path')&(p.cells==n)&(p.dt_s==450)&(p.variable=='pressure')].sort_values('depth_m')
        if len(x)!=n:continue
        h=x.pressure_head_m.to_numpy();t=x.temperature_C.to_numpy();h=np.column_stack((h[:-1],h[1:]));t=np.column_stack((t[:-1],t[1:]));d=1e-5
        for s in ('split_path','kirchhoff'):
            for order in (12,24,48):
                c=make(s,n,order);a=h.copy();b=h.copy();a[:,0]+=d;b[:,0]-=d;dl=(faces(c,a,t)-faces(c,b,t))/(2*d);a=h.copy();b=h.copy();a[:,1]+=d;b[:,1]-=d;dr=(faces(c,a,t)-faces(c,b,t))/(2*d);bad=(dl< -1e-12)|(dr>1e-12)
                rows.append(dict(cells=n,scheme=s,order=order,faces=n-1,violations=int(bad.sum()),fraction=float(bad.mean()),max_bad_derivative=float(max(0,-dl.min(),dr.max()))))
    pd.DataFrame(rows).to_csv(out/'archived_profile_audit.csv',index=False)

def replay(out):
    rows=[];schedules=[]
    for scheme in ('split_path','kirchhoff'):
        n=80;c=make(scheme,n,24);h0=c.soil.from_water(np.full(n,.25));t0=np.full(n,2.);h=h0.copy();t=t0.copy();steps=[];orig=c.step
        def record(h,t,dt,top,bottom,*a,**kw):
            result=orig(h,t,dt,top,bottom,*a,**kw);steps.append(dt);return result
        c.step=record
        for j in range(48):h,t,d=c.advance(h,t,450,Boundary(-3),Boundary(2)) # six hours
        for j,dt in enumerate(steps):schedules.append(dict(scheme=scheme,index=j,dt_s=dt))
        w=c.soil.storage(h)
        for perturb in (0.,1e-12):
            c=make(scheme,n,24);a=h0.copy();b=t0.copy();a[0]+=perturb;status='ok';msg='';count=0
            try:
                for dt in steps:a,b,d=c.step(a,b,dt,Boundary(-3),Boundary(2));count+=1
            except RuntimeError as e:status='failed';msg=str(e)
            rows.append(dict(scheme=scheme,perturbation_m=perturb,status=status,message=msg,accepted_steps=len(steps),replayed_steps=count,water_max_difference=float(np.max(np.abs(c.soil.storage(a)-w))) if status=='ok' else np.nan,temperature_max_difference_C=float(np.max(np.abs(b-t))) if status=='ok' else np.nan))
    pd.DataFrame(rows).to_csv(out/'schedule_replay.csv',index=False);pd.DataFrame(schedules).to_csv(out/'accepted_schedule.csv',index=False)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--archive',required=True);a=p.parse_args();o=Path(a.out);o.mkdir(parents=True,exist_ok=True);profile_audit(a.archive,o);replay(o)
