"""Optional comparison on the identical D008 conditional-reconstruction cases.
No calibration or selection based on target observations beyond the legacy case rule.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from .hydrothermal_benchmark import read_regions,pick,budget
from .hydrothermal1d import Soil,Boundary
from .face_flux import FaceColumn

def main(raw,out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);rows=[];pred=[]
    for site,dates,z,w,t,digest in read_regions(raw):
        s=pick(dates,w,t);d=dates[s];w=w[s];t=t[s];n=24;length=z[-1]-z[0]
        soil=Soil(residual=.005,saturated=.65 if site=='Maqu' else .45,alpha=2.,n=1.6,ks=1e-7,capacity=2e6,conductivity=1.5)
        times=np.arange(len(d))*86400;top=[Boundary(v) for v in t[:,0]];bot=[Boundary(v) for v in t[:,-1]]
        for scheme in ('harmonic','geometric','path','split_path'):
            c=FaceColumn(length,n,soil,scheme=scheme);zz=c.z+z[0];w0=np.interp(zz,z,w[0]);t0=np.interp(zz,z,t[0]);base=dict(region=site,scheme=scheme,start=str(d[0])[:10],end=str(d[-1])[:10],source_sha256=digest)
            try: W,T,D=c.integrate(w0,t0,times,top,bot,substeps=4)
            except (RuntimeError,ValueError) as e:
                rows.append(dict(**base,status='failed',message=str(e)));print(site,scheme,'failed',str(e),flush=True);continue
            L,I,*_=soil.state(W,T)
            for j,dep in enumerate(z[1:-1],1):
                pt=np.array([np.interp(dep,zz,x) for x in T]);pl=np.array([np.interp(dep,zz,x) for x in L]);pw=np.array([np.interp(dep,zz,x) for x in W]);rows.append(dict(**base,status='ok',message='',depth_m=dep,temperature_rmse_C=float(np.sqrt(np.mean((pt[1:]-t[1:,j])**2))),apparent_moisture_rmse=float(np.sqrt(np.mean((pl[1:]-w[1:,j])**2))),**budget(D)))
                pred.extend(dict(region=site,scheme=scheme,date=str(day)[:10],depth_m=dep,observed_temperature_C=ot,pred_temperature_C=p,observed_sensor_moisture=ow,pred_liquid_water=l,pred_total_water=ww,initial=(k==0)) for k,(day,ot,p,ow,l,ww) in enumerate(zip(d,t[:,j],pt,w[:,j],pl,pw)))
            print(site,scheme,'ok',flush=True)
    pd.DataFrame(rows).to_csv(out/'face_field_scores.csv',index=False);pd.DataFrame(pred).to_csv(out/'face_field_predictions.csv',index=False)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--raw',required=True);p.add_argument('--out',required=True);a=p.parse_args();main(a.raw,a.out)
