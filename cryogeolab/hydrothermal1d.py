"""Implicit conservative 1-D unsaturated thermo-hydraulic prototype (SI).
Water content is liquid-water-equivalent; rigid matrix, equal phase densities in
volume closure, local equilibrium, no vapor, no salinity or ice segregation.
Depth positive downward. Fluxes positive downward. Liquid enthalpy reference: ice at 0 C.
"""
from dataclasses import dataclass
import numpy as np
from scipy.linalg import solve_banded

RHO=1000.; LF=333700.; CW=4180.; G=9.80665; T0=273.15
BETA=LF/(G*T0)

@dataclass(frozen=True)
class Soil:
    residual:float=.03
    saturated:float=.45
    alpha:float=2.
    n:float=1.6
    ks:float=1e-6
    impedance:float=7.
    capacity:float=2e6
    conductivity:float=1.5
    def __post_init__(self):
        a=[self.residual,self.saturated,self.alpha,self.n,self.ks,self.impedance,self.capacity,self.conductivity]
        if not np.isfinite(a).all() or not 0<=self.residual<self.saturated<=1 or self.alpha<=0 or self.n<=1 or min(self.ks,self.impedance)<0 or min(self.capacity,self.conductivity)<=0: raise ValueError('invalid soil')
    @property
    def m(self): return 1-1/self.n
    def retention(self,h):
        return self.residual+(self.saturated-self.residual)*(1+(self.alpha*np.maximum(-np.asarray(h),0))**self.n)**(-self.m)
    def head(self,w):
        s=(np.asarray(w)-self.residual)/(self.saturated-self.residual)
        if np.any((s<=0)|(s>=1)): raise ValueError('water outside open unsaturated interval')
        return -np.expm1(-np.log(s)/self.m)**(1/self.n)/self.alpha
    def state(self,w,t):
        h=self.head(w); hl=h+BETA*np.minimum(t,0); liquid=self.retention(hl); ice=w-liquid
        se=(liquid-self.residual)/(self.saturated-self.residual)
        k=self.ks*np.sqrt(se)*(-np.expm1(self.m*np.log1p(-np.minimum(se**(1/self.m),1-1e-15))))**2*10**(-self.impedance*ice/self.saturated)
        H=self.capacity*np.asarray(t)+RHO*LF*liquid
        return liquid,ice,hl,k,H

@dataclass(frozen=True)
class Boundary:
    temperature:float|None=None
    water_flux:float=0.
    inflow_temperature:float|None=None
    def __post_init__(self):
        if not np.isfinite(self.water_flux) or any(x is not None and not np.isfinite(x) for x in (self.temperature,self.inflow_temperature)): raise ValueError('invalid boundary')

class Column:
    def __init__(self,length,cells,soil,gravity=True,advection=True):
        if not np.isfinite(length) or length<=0 or int(cells)!=cells or cells<2: raise ValueError('invalid grid')
        self.soil=soil;self.n=int(cells);self.dz=length/cells;self.z=(np.arange(cells)+.5)*self.dz;self.gravity=float(gravity);self.advection=advection
    def fluxes(self,w,t,top,bottom):
        l,i,h,k,H=self.soil.state(w,t)
        kh=np.divide(2*k[:-1]*k[1:],k[:-1]+k[1:],out=np.zeros(self.n-1),where=k[:-1]+k[1:]>0)
        q=np.r_[top.water_flux,kh*(self.gravity-np.diff(h)/self.dz),bottom.water_flux]
        f=np.r_[0. if top.temperature is None else 2*self.soil.conductivity*(top.temperature-t[0])/self.dz,-self.soil.conductivity*np.diff(t)/self.dz,0. if bottom.temperature is None else 2*self.soil.conductivity*(t[-1]-bottom.temperature)/self.dz]
        if self.advection:
            tu=np.where(q[1:-1]>=0,t[:-1],t[1:]);
            def entry(b):
                if b.inflow_temperature is not None:return b.inflow_temperature
                if b.temperature is not None:return b.temperature
                raise ValueError('inflow needs temperature')
            ta=entry(top) if q[0]>0 else t[0];tb=entry(bottom) if q[-1]<0 else t[-1]
            f+=RHO*q*(LF+CW*np.r_[ta,tu,tb])
        return q,f,H
    def step(self,w,t,dt,top,bottom,tol=1e-9,maxiter=45):
        w=np.asarray(w,float);t=np.asarray(t,float)
        if w.shape!=(self.n,) or t.shape!=w.shape or not np.isfinite(w).all() or not np.isfinite(t).all() or not np.isfinite(dt) or dt<=0: raise ValueError('invalid state or timestep')
        H0=self.soil.state(w,t)[-1];x=np.column_stack((w,t)).ravel(); fac=dt/self.dz; C=self.soil.capacity
        def residual(x):
            a,b=x[::2],x[1::2];q,f,H=self.fluxes(a,b,top,bottom)
            return np.column_stack(((a-w-fac*(q[:-1]-q[1:]))/.1,(H-H0-fac*(f[:-1]-f[1:]))/C)).ravel()
        r=residual(x)
        for it in range(maxiter):
            norm=np.max(np.abs(r))
            if norm<tol:
                a,b=x[::2].copy(),x[1::2].copy();q,f,H=self.fluxes(a,b,top,bottom)
                return a,b,dict(water_change_m=float(np.sum(a-w)*self.dz),water_boundary_m=float(dt*(q[0]-q[-1])),energy_change_J_m2=float(np.sum(H-H0)*self.dz),energy_boundary_J_m2=float(dt*(f[0]-f[-1])),iterations=it,steps=1)
            ab=np.zeros((7,len(x)))
            # Each column affects its own and adjacent cells only. 3-colour finite differences for each field.
            for v in (0,1):
                for c in range(3):
                    ids=2*np.arange(c,self.n,3)+v
                    if not len(ids):continue
                    delta=np.full(len(ids),1e-7 if v==0 else 1e-5)
                    if v==0: delta=np.where(x[ids]+delta>=self.soil.saturated,-delta,delta)
                    xp=x.copy();xp[ids]+=delta;dr=residual(xp)-r
                    for j,d in zip(ids,delta):
                        lo=max(0,2*(j//2-1));hi=min(len(x),2*(j//2+2)); rows=np.arange(lo,hi);ab[3+rows-j,j]=dr[rows]/d
            try: direction=solve_banded((3,3),ab,-r,check_finite=False)
            except np.linalg.LinAlgError as e:raise RuntimeError('singular Jacobian') from e
            for j in range(30):
                y=x+direction*2.**(-j);a=y[::2]
                if not np.isfinite(y).all() or np.any(a<=self.soil.residual) or np.any(a>=self.soil.saturated):continue
                ry=residual(y)
                if np.max(np.abs(ry))<norm:x,r=y,ry;break
            else:raise RuntimeError('line search failed')
        raise RuntimeError('Newton iteration limit')
    def advance(self,w,t,dt,top,bottom,min_dt=30.):
        try:return self.step(w,t,dt,top,bottom)
        except RuntimeError:
            if dt/2<min_dt:raise
            a,b,d1=self.advance(w,t,dt/2,top,bottom,min_dt);a,b,d2=self.advance(a,b,dt/2,top,bottom,min_dt)
            return a,b,{k:(max(d1[k],d2[k]) if k=='iterations' else d1[k]+d2[k]) for k in d1}
    def integrate(self,w,t,times,top,bottom,substeps=1):
        times=np.asarray(times,float)
        if len(times)<2 or not np.isfinite(times).all() or np.any(np.diff(times)<=0) or len(top)!=len(times) or len(bottom)!=len(times) or int(substeps)!=substeps or substeps<1:raise ValueError('invalid forcing')
        def interp(a,b,f):
            def val(x,y):
                if x is None and y is None:return None
                if x is None or y is None:raise ValueError('boundary type changes')
                return x+(y-x)*f
            return Boundary(val(a.temperature,b.temperature),val(a.water_flux,b.water_flux),val(a.inflow_temperature,b.inflow_temperature))
        W=[np.array(w,float)];T=[np.array(t,float)];diag=[]
        for i,dt in enumerate(np.diff(times)):
            for j in range(1,substeps+1):
                f=j/substeps; w,t,d=self.advance(w,t,dt/substeps,interp(top[i],top[i+1],f),interp(bottom[i],bottom[i+1],f));diag.append(d)
            W.append(w.copy());T.append(t.copy())
        return np.array(W),np.array(T),diag
