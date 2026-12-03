"""Lagged freeze-thaw degradation of the small-strain THM model.
Damage changes stiffness and mobility at the following accepted step. Not a
fracture law or experimentally calibrated constitutive model.
"""
from dataclasses import dataclass
import numpy as np
from .thm2d import THM2D
from .mechanical2d import Elastic2D

@dataclass(frozen=True)
class DamageLaw:
    rate: float = 6.
    maximum: float = .8
    mobility_gain: float = 2.
    stress_scale: float = 0. # Pa; zero disables stress inhibition
    def __post_init__(self):
        if not np.isfinite([self.rate,self.maximum,self.mobility_gain,self.stress_scale]).all() or self.rate<0 or not 0<=self.maximum<1 or self.mobility_gain<0 or self.stress_scale<0:
            raise ValueError('invalid damage law')
    def damage(self, exposure):
        return self.maximum*(-np.expm1(-self.rate*np.asarray(exposure)))
    def factors(self, exposure):
        d=self.damage(exposure)
        return 1-d, np.exp(self.mobility_gain*d)

def thaw_increment(old_ice,new_ice):
    return np.maximum(np.asarray(old_ice)-np.asarray(new_ice),0.)

class DamageTHM(THM2D):
    def __init__(self,*args,law=DamageLaw(),**kwargs):
        super().__init__(*args,**kwargs)
        self.law=law;self.E0=self.mech.E.reshape(self.g.shape).copy();self.nu0=self.mech.nu.reshape(self.g.shape).copy();self.mx0=self.mx.copy();self.mz0=self.mz.copy()
        self.exposure=np.zeros(self.g.shape);self._compression=np.zeros(self.g.shape)
    def initialize(self,h,T):
        self.exposure=np.zeros(self.g.shape);self._compression=np.zeros(self.g.shape);self._properties()
        return super().initialize(h,T)
    def _properties(self):
        e,k=self.law.factors(self.exposure)
        self.mech=Elastic2D(self.g,self.E0*e,self.nu0);self.mx=self.mx0*k;self.mz=self.mz0*k
    def elastic(self,s,traction=(0.,0.)):
        r=super().elastic(s,traction);self._compression=np.maximum(-r['effective_stress'][...,1],0.)
        return r
    def kinetics(self,old,h,T,ev,lens,dt):
        if self.law.stress_scale==0:return super().kinetics(old,h,T,ev,lens,dt)
        _,l,*_=self.soil.pressure_state(h,T);cold=np.maximum(-T,0);gate=(cold/.2)*np.exp(1-cold/.2)
        rate=self.p.growth*gate*np.clip(l/self.porosity,0,1)*np.exp(-self._compression/self.law.stress_scale)
        I=(old.lens+dt*rate)/(1+dt*(rate/self.p.lens_max+self.p.melt*np.maximum(T,0))) if self.p.lens_max>0 else np.zeros_like(l)
        from .thm2d import ICE_RATIO
        return I,old.collapse+self.p.collapse_fraction*ICE_RATIO*np.maximum(old.lens-I,0)
    def step(self,old,dt,water=None,heat=None,traction=(0.,0.),**kwargs):
        self._properties();_,_,i0,_=self.storage(old)
        trial,r,d=super().step(old,dt,water,heat,traction,**kwargs)
        _,_,i1,_=self.storage(trial)
        # Separate pore ice and segregated ice melt; no cancellation.
        inc=thaw_increment(i0,i1)+thaw_increment(old.lens,trial.lens)
        used=self.law.damage(self.exposure);self.exposure=self.exposure+inc
        nxt=self.law.damage(self.exposure)
        d.update(damage_used_max=float(used.max()),damage_next_max=float(nxt.max()),melt_exposure_increment=float(inc.sum()*self.g.volume))
        r['damage_used']=used;r['damage_next']=nxt.copy();r['exposure']=self.exposure.copy()
        return trial,r,d
