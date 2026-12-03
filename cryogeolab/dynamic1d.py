"""Rigid unsaturated four-phase thermal closure, with water-equivalent storage.
No mechanical expansion, positive-pressure storage or air enthalpy transport.
Hydraulic closure is inherited; volume constraints apply to actual cell states.
"""
from dataclasses import dataclass
import numpy as np
from .pressure1d import PressureSoil, PressureColumn
from .hydrothermal1d import RHO, LF, CW
from .thermal import phase_volumes, thermal_mixing, sensible_capacity, RHO_I

@dataclass(frozen=True)
class DynamicSoil(PressureSoil):
    mixing: str = 'geometric'
    dynamic_k: bool = True
    dynamic_c: bool = True
    density_aware: bool = True
    solid_k: float = 2.5
    solid_c: float = 2.0e6
    ice_c: float = 2100.0 # J kg^-1 K^-1
    def __post_init__(self):
        super().__post_init__()
        if self.mixing not in ('parallel','series','geometric') or not np.all(np.isfinite([self.solid_k,self.solid_c,self.ice_c])) or min(self.solid_k,self.solid_c,self.ice_c)<=0:
            raise ValueError('invalid thermal closure')
    def thermal_state(self,w,l):
        w,l=np.broadcast_arrays(np.asarray(w,float),np.asarray(l,float))
        if self.density_aware:
            f=phase_volumes(self.saturated,w,l);rho_i=RHO_I
        else:
            air=self.saturated-w
            if np.any(air < -1e-12) or np.any(l<0) or np.any(w<l):raise ValueError('invalid equal-volume phase fractions')
            f=np.stack([np.full_like(w,1-self.saturated),l,w-l,np.maximum(air,0)],axis=-1);rho_i=RHO
        # The ice capacity is mass-consistent even for the equal-volume diagnostic.
        k=thermal_mixing(f,np.array([self.solid_k,.6,2.2,.025]),self.mixing)
        c=sensible_capacity(f,np.array([self.solid_c,RHO*CW,rho_i*self.ice_c,1200.]))
        return f,k,c
    def pressure_state(self,h,t):
        w,l,i,hl,k,_=super().pressure_state(h,t)
        if np.any(np.asarray(h)>0):raise ValueError('positive pressure outside rigid unsaturated closure')
        _,_,c=self.thermal_state(w,l)
        H=(c if self.dynamic_c else self.capacity)*np.asarray(t)+RHO*LF*l
        return w,l,i,hl,k,H

class DynamicColumn(PressureColumn):
    def fluxes(self,h,t,top,bottom):
        # Preserve the hydraulic face algorithm exactly; replace thermal flux.
        q,_,w,H=super().fluxes(h,t,top,bottom)
        _,l,*_=self.soil.pressure_state(h,t)
        _,k,_=self.soil.thermal_state(w,l)
        if not self.soil.dynamic_k:k=np.full_like(k,self.soil.conductivity)
        kf=2*k[:-1]*k[1:]/(k[:-1]+k[1:])
        f=np.r_[0 if top.temperature is None else 2*k[0]*(top.temperature-t[0])/self.dz,-kf*np.diff(t)/self.dz,0 if bottom.temperature is None else 2*k[-1]*(t[-1]-bottom.temperature)/self.dz]
        if self.advection:
            def entry(b):
                val=b.inflow_temperature if b.inflow_temperature is not None else b.temperature
                if val is None:raise ValueError('inflow needs temperature')
                return val
            tu=np.where(q[1:-1]>=0,t[:-1],t[1:]);f+=RHO*q*(LF+CW*np.r_[entry(top) if q[0]>0 else t[0],tu,entry(bottom) if q[-1]<0 else t[-1]])
        return q,f,w,H
    def step(self,h,t,dt,top,bottom,**kwargs):
        # Reject rather than clip invalid states, including Newton trial states.
        # The time controller can shorten the step; this is not a saturated solver.
        self.soil.pressure_state(h,t)
        try:return super().step(h,t,dt,top,bottom,**kwargs)
        except ValueError as exc:raise RuntimeError(f'dynamic closure trial rejected: {exc}') from exc
