"""Unified air/water/ice reference-volume prototype. Gauge stress (Pa), SI.
Air is an atmospheric reservoir, not an independently transported phase.
Negative liquid pressure can represent metastable tension; no cavitation model.
Retention of combined condensed phases is a candidate phenomenological closure.
"""
from dataclasses import dataclass
import numpy as np
from .saturated1d import SaturatedSoil, SaturatedColumn, Boundary, RHO, RHO_I, LF, CW, T0

@dataclass(frozen=True)
class UnifiedSoil(SaturatedSoil):
    air_entry: float = 5000.
    suction_scale: float = 30000.
    residual_saturation: float = .05
    retention_exponent: float = 2.
    pressure_shift: float = 1.
    tension_limit: float = 5e6
    conductivity_air: float = .025
    capacity_air: float = 1200.
    def __post_init__(self):
        super().__post_init__()
        if not np.isfinite([self.air_entry,self.suction_scale,self.residual_saturation,self.retention_exponent,self.pressure_shift,self.tension_limit,self.conductivity_air,self.capacity_air]).all() or not (0<=self.air_entry<101325 and self.suction_scale>0 and 0<=self.residual_saturation<1 and self.retention_exponent>1 and 0<=self.pressure_shift<=1 and self.tension_limit>self.air_entry and self.conductivity_air>0 and self.capacity_air>=0): raise ValueError('unified material parameters')
    def saturation(self,p):
        u=np.maximum(-np.asarray(p,float)-self.air_entry,0)/self.suction_scale
        v=self.retention_exponent
        return self.residual_saturation+(1-self.residual_saturation)*(1+u**v)**(-(1-1/v))
    def state(self,p,t,check=True):
        p,t=np.broadcast_arrays(np.asarray(p,float),np.asarray(t,float))
        S=self.saturation(p)
        # Empirical freezing curve shifted by suction depression with zero-ice-pressure reference.
        # This is not a full pressure-dependent SFCC from pore-scale equilibrium.
        delta=np.maximum(-t+self.pressure_shift*np.minimum(p,0)*T0/(RHO*LF),0.)
        x=self.max_ice*(-np.expm1(-delta/self.freeze_scale))
        pi=RHO_I*(p/RHO-LF*np.minimum(t,0)/T0)
        rw=RHO*(1+p/self.kw);ri=RHO_I*(1+pi/self.ki)
        if np.any(rw<=0) or np.any(ri<=0):raise ValueError('nonpositive phase density')
        aw=(1-x)/rw;ai=x/ri;v=aw+ai
        mix=S*(aw*p+ai*pi)/v # pore volume weighted, air gauge pressure = 0
        e=np.zeros_like(p) if self.rigid else (self.biot*mix-self.load)/self.modulus
        J=1+e;P=self.n0+e
        if np.any(P<=0) or np.any(J<=0):raise ValueError('nonpositive pore volume')
        m=P*S/v;L=m*(1-x);I=m*x;vl=L/rw;vi=I/ri;va=P*(1-S);n=P/J
        H=((1-self.n0)*self.capacity_solid+L*CW+I*2100.+va*self.capacity_air)*t+L*LF
        k=np.exp(((1-self.n0)*np.log(self.conductivity_solid)+vl*np.log(.57)+vi*np.log(2.2)+va*np.log(self.conductivity_air))/J)
        K=self.ks*(vl/P)**3*(n/self.n0)**3*((1-self.n0)/(1-n))**2
        valid=(p>=-self.tension_limit)&((p>=-101325.)|(va>1e-12))&(abs(e)<=.15)&(abs(p/self.kw)<=.05)&((x==0)|(abs(pi/self.ki)<=.05))
        if check and not np.all(valid):raise ValueError(f'outside unified closure range: min gauge pw={p.min():g} Pa; max strain={abs(e).max():g}')
        return dict(p=p,t=t,pi=pi,x=x,rw=rw,ri=ri,m=m,L=L,I=I,vl=vl,vi=vi,va=va,S=S,J=J,n=n,e=e,mix=mix,H=H,k=k,K=K,valid=valid,tensile=p < -101325.)

class UnifiedColumn(SaturatedColumn):
    def __init__(self,length,cells,soil=UnifiedSoil()):
        super().__init__(length,cells,soil)
