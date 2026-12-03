"""Moving 0 C isotherm manufactured solution with C1 suction regularization.
Forcing computed from prescribed fields, independent of numerical face closure.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from numpy.polynomial.legendre import leggauss
from .reference_benchmark import retention_derivative,ManufacturedColumn
from .monotone1d import SmoothSoil
from .hydrothermal1d import BETA,RHO,LF,CW,Boundary

def exact(s,z,t):
    z=np.asarray(z);k=2*np.pi/.3;omega=2*np.pi/7200;h=-1.2+.08*np.sin(k*z)*np.cos(omega*t);hz=.08*k*np.cos(k*z)*np.cos(omega*t);ht=-.08*omega*np.sin(k*z)*np.sin(omega*t)
    T=.5*(z/.3)-.08-.14*t/1800;Tz=.5/.3;Tt=-.14/1800
    x=np.clip(-T/s.freeze_width,0,1);ds=BETA*np.where(T>=0,0,np.where(T<=-s.freeze_width,1,4*x-3*x*x))
    w,l,ice,hl,K,H=s.pressure_state(h,T);q=K*(1-hz-ds*Tz);f=-s.conductivity*Tz+RHO*q*(LF+CW*T)
    wt=retention_derivative(s,h)*ht;Ht=s.capacity*Tt+RHO*LF*retention_derivative(s,hl)*(ht+ds*Tt)
    return h,T,q,f,wt,Ht
class MovingColumn(ManufacturedColumn):
    def set_forcing(self,time,regime=None):
        edges=np.linspace(0,.3,self.n+1);_,_,q,f,_,_=exact(self.soil,edges,time);nodes,weights=leggauss(12)
        # split volume quadrature where T=0 or T=-freeze_width
        z0=.3*(.08+.14*time/1800)/.5;zw=z0-.3*self.soil.freeze_width/.5
        sw=np.zeros(self.n);se=np.zeros(self.n)
        for j,(a,b) in enumerate(zip(edges[:-1],edges[1:])):
            cuts=sorted([a,b]+[v for v in (z0,zw) if a<v<b]);
            for left,right in zip(cuts[:-1],cuts[1:]):
                z=(left+right)/2+(right-left)*nodes/2;_,_,_,_,wt,Ht=exact(self.soil,z,time);sw[j]+=(right-left)/2*(wt@weights);se[j]+=(right-left)/2*(Ht@weights)
        self.exact_boundary=(q[[0,-1]],f[[0,-1]]);self.source_q=np.r_[0,np.cumsum(sw+np.diff(q))];self.source_f=np.r_[0,np.cumsum(se+np.diff(f))]

def run(n,dt):
    s=SmoothSoil(freeze_width=.05);c=MovingColumn(.3,n,soil=s,order=24);h,t,*_=exact(s,c.z,0);maxr=0.
    for j in range(round(1800/dt)):
        c.set_forcing((j+1)*dt);h,t,d=c.step(h,t,dt,Boundary(),Boundary(),tol=1e-8);maxr=max(maxr,d['max_residual'])
    he,te,*_=exact(s,c.z,1800);w,_,i,*_=s.pressure_state(h,t);we,_,ie,*_=s.pressure_state(he,te)
    row=dict(cells=n,dt_s=dt,status='ok',max_scaled_residual=maxr)
    for k,a,b in [('head',h,he),('temperature',t,te),('water',w,we),('ice',i,ie)]:row[k+'_rmse']=float(np.sqrt(np.mean((a-b)**2)))
    return row

def main(out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);rows=[]
    for n,dt in [(20,120),(40,60),(80,30),(40,120),(40,30)]:
        try:r=run(n,dt)
        except RuntimeError as e:r=dict(cells=n,dt_s=dt,status='failed',message=str(e))
        rows.append(r);print(r,flush=True)
    pd.DataFrame(rows).to_csv(out/'moving_mms.csv',index=False)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--out',required=True);main(a.parse_args().out)
