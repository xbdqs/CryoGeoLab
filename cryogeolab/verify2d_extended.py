"""Supplementary spatial advection and face mobility tests, independent of time integrator."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.integrate import quad
from numpy.polynomial.legendre import leggauss
from .hydrothermal2d import Hydrothermal2D,Grid2D
from .pressure1d import PressureSoil
from .hydrothermal1d import RHO,LF,CW

def run(out):
    out=Path(out);rows=[];faces=[]
    # Warm unsaturated high-advection case. Independent analytic spatial derivatives
    # at a fixed time; the temperature field is deliberately not isothermal.
    soil=PressureSoil(ks=1e-3,impedance=0.,conductivity=.05)
    for scheme in ('upwind','centered'):
        for n in (8,16,32,64,128):
            g=Grid2D(1.,.8,n,n);s=Hydrothermal2D(g,soil,gravity=False,advection_scheme=scheme);x,z=g.mesh;ax=np.pi/g.width;az=np.pi/g.height;c=np.cos(ax*x)*np.cos(az*z);cx=-ax*np.sin(ax*x)*np.cos(az*z);cz=-az*np.cos(ax*x)*np.sin(az*z)
            h=-.5+.2*c;t=10+5*c;hx=.2*cx;hz=.2*cz;tx=5*cx;tz=5*cz
            def K(h):
                se=(1+(-soil.alpha*h)**soil.n)**(-soil.m);return soil.ks*np.sqrt(se)*(1-(1-se**(1/soil.m))**soil.m)**2
            k=K(h);d=1e-4;kp=(K(h-2*d)-8*K(h-d)+8*K(h+d)-K(h+2*d))/(12*d)
            divq=-kp*(hx*hx+hz*hz)+k*.2*(ax*ax+az*az)*c;qx=-k*hx;qz=-k*hz
            # Sensible advective divergence only: explicitly isolate its numerical error.
            target=RHO*CW*(t*divq+qx*tx+qz*tz)
            rate=s.rates(h,t,s.compile({},{}));a,b=rate[:2]
            ux=np.where(a>=0,t[:,:-1],t[:,1:]) if scheme=='upwind' else (t[:,:-1]+t[:,1:])/2
            uz=np.where(b>=0,t[:-1,:],t[1:,:]) if scheme=='upwind' else (t[:-1,:]+t[1:,:])/2
            zero={side:np.zeros(len(ids)) for side,ids in s.indices.items()};calc=-s.net(RHO*CW*a*ux,RHO*CW*b*uz,zero)/g.volume
            rows.append(dict(scheme=scheme,n=n,sensible_advection_rmse_W_m3=float(np.sqrt(np.mean((calc-target)**2)))))
    # Candidate path average via fixed Gauss-Legendre integration, against adaptive quadrature.
    # Isothermal homogeneous horizontal steady flow is a Kirchhoff integral problem.
    soil=PressureSoil(ks=2e-6,impedance=3.);nodes,weights=leggauss(12)
    for T in (.2,-.01,-.03):
        for delta in (.1,.5,1.,2.):
            a=-.5;b=a-delta;k=lambda h:soil.pressure_state(h,T)[4];ka=float(k(a));kb=float(k(b));ref=quad(lambda h:float(k(h)),b,a,epsabs=1e-19,epsrel=1e-11)[0]/delta
            path=float(np.dot(weights,k((a+b)/2+delta/2*nodes))/2);harm=2*ka*kb/(ka+kb)
            faces.append(dict(T_C=T,delta_head_m=delta,reference_K=ref,harmonic_K=harm,path_K=path,harmonic_rel=(harm-ref)/ref,path_rel=(path-ref)/ref))
    pd.DataFrame(rows).to_csv(out/'advection_spatial.csv',index=False);pd.DataFrame(faces).to_csv(out/'candidate_path.csv',index=False)
    print(pd.DataFrame(rows).to_string(index=False));print(pd.DataFrame(faces).to_string(index=False))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);run(p.parse_args().out)
