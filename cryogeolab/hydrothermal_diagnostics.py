"""Independent spatial/time refinement and exact steady warm advection-diffusion."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from .hydrothermal1d import Column,Soil,Boundary,RHO,CW
from .hydrothermal_benchmark import budget

def main(out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);rows=[];p=[]
    soil=Soil(ks=1e-4);w0=.40;L=.3;q=float(soil.state(np.array([w0]),np.array([4.]))[3][0]);pe=RHO*CW*q*L/soil.conductivity
    for n in (20,40,80):
        c=Column(L,n,soil);exact=2+6*np.expm1(pe*c.z/L)/np.expm1(pe);w=np.full(n,w0);top=Boundary(2,q);bottom=Boundary(8,q);times=np.arange(49)*3600
        W,T,D=c.integrate(w,exact,times,[top]*49,[bottom]*49)
        rows.append(dict(cells=n,peclet=pe,water_flux_m_s=q,temperature_rmse_C=float(np.sqrt(np.mean((T[-1]-exact)**2))),max_water_change=float(np.max(np.abs(W[-1]-w))),**budget(D)))
        p.extend(dict(cells=n,depth_m=z,exact_C=e,simulated_C=t) for z,e,t in zip(c.z,exact,T[-1]))
    pd.DataFrame(rows).to_csv(out/'steady_advection_scores.csv',index=False);pd.DataFrame(p).to_csv(out/'steady_advection_profiles.csv',index=False)
    cases=[]
    for n,dt in [(40,3600),(40,1800),(40,900),(40,450),(20,900),(80,900),(160,900),(160,450)]:
        c=Column(.3,n,Soil());times=np.arange(0,48*3600+1,dt);W,T,D=c.integrate(np.full(n,.25),np.full(n,2.),times,[Boundary(-3)]*len(times),[Boundary(2)]*len(times));cases.append(dict(cells=n,dt_s=dt,upper_water_change_mm=float(np.sum(W[-1,:n//2]-.25)*c.dz*1000),mean_T_C=float(T[-1].mean()),**budget(D)))
    pd.DataFrame(cases).to_csv(out/'refinement_scores.csv',index=False)
    print(pd.DataFrame(rows).to_string(index=False));print(pd.DataFrame(cases).to_string(index=False))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);a=p.parse_args();main(a.out)
