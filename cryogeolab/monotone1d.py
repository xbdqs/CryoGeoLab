"""Experimental Kirchhoff face closure at fixed mean face temperature."""
from dataclasses import dataclass
import numpy as np
from .pressure1d import PressureColumn,PressureSoil
from .hydrothermal1d import BETA,RHO,LF,CW
@dataclass(frozen=True)
class SmoothSoil(PressureSoil):
    freeze_width:float=0.
    def __post_init__(self):
        super().__post_init__()
        if not np.isfinite(self.freeze_width) or self.freeze_width<0:raise ValueError('freeze width')
    def suction(self,t):
        t=np.asarray(t,float);f=np.minimum(t,0.)
        if self.freeze_width:
            x=np.clip(-t/self.freeze_width,0,1);f=np.where((t<0)&(t>-self.freeze_width),-self.freeze_width*(2*x*x-x*x*x),f)
        return BETA*f
    def pressure_state(self,h,t):
        h,t=np.asarray(h,float),np.asarray(t,float);hl=h+self.suction(t);w=self.storage(h);l=self.storage(hl);ice=np.maximum(w-l,0.)
        se=np.clip((self.retention(hl)-self.residual)/(self.saturated-self.residual),0,1)
        with np.errstate(divide='ignore',invalid='ignore'):term=-np.expm1(self.m*np.log1p(-se**(1/self.m)))
        k=self.ks*np.sqrt(se)*term**2*10**(-self.impedance*ice/self.saturated)
        return w,l,ice,hl,k,self.capacity*t+RHO*LF*l
class KirchhoffColumn(PressureColumn):
    def __init__(self,*args,**kwargs):
        kwargs.setdefault('soil',SmoothSoil());kwargs.setdefault('order',24);kwargs['scheme']='split_path';super().__init__(*args,**kwargs)
    def conductivity_at(self,hl,t):return self.soil.pressure_state(hl-self.soil.suction(t),t)[4]
    def integral(self,a,b,t):
        a,b,t=np.broadcast_arrays(np.asarray(a,float),np.asarray(b,float),np.asarray(t,float));lo=np.minimum(a,b);hi=np.maximum(a,b);cut=np.clip(self.soil.suction(t),lo,hi);zero=np.clip(0.,lo,hi);ans=np.zeros_like(lo)
        for left,right in ((lo,cut),(cut,zero),(zero,hi)):
            A=np.sign(left)*np.log1p(np.abs(left));B=np.sign(right)*np.log1p(np.abs(right));u=(A[...,None]+B[...,None])/2+(B-A)[...,None]*self.nodes/2;p=np.sign(u)*np.expm1(np.abs(u))
            ans+=((B-A)/2)*np.sum(self.conductivity_at(p,t[...,None])*np.exp(np.abs(u))*self.weights,axis=-1)
        return np.sign(b-a)*ans
    def water_faces(self,h,t):
        hl=h+self.soil.suction(t);return self.integral(hl[1:]-self.gravity*self.dz/2,hl[:-1]+self.gravity*self.dz/2,(t[:-1]+t[1:])/2)/self.dz
    def fluxes(self,h,t,top,bottom):
        w,l,i,hl,k,H=self.soil.pressure_state(h,t);qint=self.water_faces(h,t);q=np.r_[top.water_flux,qint,bottom.water_flux];lam=self.soil.conductivity
        f=np.r_[0 if top.temperature is None else 2*lam*(top.temperature-t[0])/self.dz,-lam*np.diff(t)/self.dz,0 if bottom.temperature is None else 2*lam*(t[-1]-bottom.temperature)/self.dz]
        if self.advection:
            def entry(b):
                x=b.inflow_temperature if b.inflow_temperature is not None else b.temperature
                if x is None:raise ValueError('inflow needs temperature')
                return x
            tu=np.where(qint>=0,t[:-1],t[1:]);f+=RHO*q*(LF+CW*np.r_[entry(top) if q[0]>0 else t[0],tu,entry(bottom) if q[-1]<0 else t[-1]])
        return q,f,w,H

class SeriesKirchhoffColumn(KirchhoffColumn):
    """Harmonic combination of two signed isothermal integrals.
    Approximate resistance closure, exact for constant mobilities on each half.
    Monotone in each endpoint in the exact integral limit at fixed temperatures.
    """
    def water_faces(self,h,t):
        hl=h+self.soil.suction(t);a=hl[1:]-self.gravity*self.dz/2;b=hl[:-1]+self.gravity*self.dz/2
        q1=self.integral(a,b,t[:-1])/self.dz;q2=self.integral(a,b,t[1:])/self.dz
        return np.divide(2*q1*q2,q1+q2,out=np.zeros_like(q1),where=q1+q2!=0)
