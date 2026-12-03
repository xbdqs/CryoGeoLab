"""Matched D008 regional reconstruction using revised solver (no parameter tuning)."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from .hydrothermal_benchmark import read_regions,pick,budget
from .pressure1d import PressureSoil,PressureColumn
from .hydrothermal1d import Boundary

def main(raw,out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);rows=[];pred=[]
    for site,dates,z,w,t,digest in read_regions(raw):
        sl=pick(dates,w,t);d=dates[sl];w=w[sl];t=t[sl];n=24
        soil=PressureSoil(residual=.005,saturated=.65 if site=='Maqu' else .45,alpha=2.,n=1.6,ks=1e-7,capacity=2e6,conductivity=1.5)
        for scheme in ('harmonic','split_path'):
            c=PressureColumn(z[-1]-z[0],n,soil,scheme=scheme);zz=c.z+z[0];h=soil.from_water(np.interp(zz,z,w[0]));temp=np.interp(zz,z,t[0]);W=[soil.storage(h)];L=[soil.pressure_state(h,temp)[1]];T=[temp.copy()];diag=[];base=dict(region=site,scheme=scheme,start=str(d[0])[:10],end=str(d[-1])[:10],source_sha256=digest)
            try:
                for j in range(1,len(d)):
                    for k in range(1,5):
                        b=t[j-1]+(t[j]-t[j-1])*k/4;h,temp,dd=c.advance(h,temp,21600,Boundary(b[0]),Boundary(b[-1]));diag.append(dd)
                    ww,ll,*_=soil.pressure_state(h,temp);W.append(ww);L.append(ll);T.append(temp.copy())
            except (ValueError,RuntimeError) as exc:rows.append(dict(**base,status='failed',message=str(exc)));continue
            for j,dep in enumerate(z[1:-1],1):
                pt=np.array([np.interp(dep,zz,x) for x in T]);pl=np.array([np.interp(dep,zz,x) for x in L]);pw=np.array([np.interp(dep,zz,x) for x in W]);rows.append(dict(**base,status='ok',message='',depth_m=dep,temperature_rmse_C=float(np.sqrt(np.mean((pt[1:]-t[1:,j])**2))),apparent_moisture_rmse=float(np.sqrt(np.mean((pl[1:]-w[1:,j])**2))),rejected_steps=sum(x['rejected_steps'] for x in diag),**budget(diag)))
                pred.extend(dict(region=site,scheme=scheme,date=str(day)[:10],depth_m=dep,observed_temperature_C=ot,pred_temperature_C=p,observed_sensor_moisture=ow,pred_liquid_water=l,pred_total_water=ww,initial=(k==0)) for k,(day,ot,p,ow,l,ww) in enumerate(zip(d,t[:,j],pt,w[:,j],pl,pw)))
            print(site,scheme,'ok',flush=True)
    pd.DataFrame(rows).to_csv(out/'pressure_field_scores.csv',index=False);pd.DataFrame(pred).to_csv(out/'pressure_field_predictions.csv',index=False)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--raw',required=True);p.add_argument('--out',required=True);a=p.parse_args();main(a.raw,a.out)
