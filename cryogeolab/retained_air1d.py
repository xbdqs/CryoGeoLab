"""Candidate entrapped-air ceiling and ice-pressure weighting, not calibrated phase mechanics.
Fixed spatial ceiling models persistent trapped gas volume fraction of pores;
no gas mass equation or hysteresis. Reference model recovered at ceiling=1, weight=1.
"""
from dataclasses import dataclass
import numpy as np
from .unified1d import UnifiedSoil, RHO, RHO_I, LF, CW, T0

@dataclass(frozen=True)
class RetainedAirSoil(UnifiedSoil):
    ceiling: float | tuple = 1.
    ice_weight: float = 1.
    def __post_init__(self):
        super().__post_init__()
        a=np.asarray(self.ceiling,float)
        if not np.all(np.isfinite(a)) or np.any(a<=self.residual_saturation) or np.any(a>1) or not 0<=self.ice_weight<=1: raise ValueError('air/stress parameters')
    def saturation(self,p):
        s=super().saturation(p)
        return self.residual_saturation+(np.asarray(self.ceiling)-self.residual_saturation)*(s-self.residual_saturation)/(1-self.residual_saturation)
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
        mix=S*(aw*p+self.ice_weight*ai*pi)/v # pore volume weighted, air gauge pressure = 0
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

