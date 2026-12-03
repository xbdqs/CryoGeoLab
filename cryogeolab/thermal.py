"""SI-unit constitutive building blocks; no implicit fitting or extrapolation."""
import numpy as np
from scipy.interpolate import PchipInterpolator

RHO_W=1000.0
RHO_I=917.0
L_F=333700.0

def phase_volumes(porosity, water_equivalent, liquid):
    """Fixed bulk-volume assumption; raises if ice expansion exceeds pore space."""
    n,w,u=np.broadcast_arrays(porosity,water_equivalent,liquid)
    if not np.all(np.isfinite([n,w,u])) or np.any((n<0)|(n>1)|(u<0)|(w<u)):
        raise ValueError('Invalid porosity/water fractions')
    ice=(w-u)*RHO_W/RHO_I
    air=n-u-ice
    if np.any(air < -1e-12): raise ValueError('Ice and liquid exceed available pore volume')
    return np.stack([1-n,u,ice,np.maximum(air,0)],axis=-1)

def thermal_mixing(fractions, conductivities, method='geometric'):
    f=np.asarray(fractions,float); k=np.asarray(conductivities,float)
    if f.shape[-1]!=4 or k.shape!=(4,) or np.any(~np.isfinite(f)) or np.any(~np.isfinite(k)) or np.any(f<0) or np.any(k<=0) or not np.allclose(f.sum(axis=-1),1): raise ValueError('Invalid phase fractions or conductivities')
    if method=='parallel': return (f*k).sum(axis=-1)
    if method=='series': return 1/(f/k).sum(axis=-1)
    if method=='geometric': return np.exp((f*np.log(k)).sum(axis=-1))
    raise ValueError(method)

def sensible_capacity(fractions, capacities):
    f=np.asarray(fractions,float); c=np.asarray(capacities,float)
    if f.shape[-1]!=4 or c.shape!=(4,) or np.any(~np.isfinite(f)) or np.any(~np.isfinite(c)) or np.any(f<0) or np.any(c<=0) or not np.allclose(f.sum(axis=-1),1): raise ValueError('Invalid phases or capacities')
    return (f*c).sum(axis=-1)

def ice_impedance(relative_unfrozen, ice_saturation, beta):
    """Example closure, not calibrated: kr_liquid * 10**(-beta * Si)."""
    k,s,b=np.broadcast_arrays(relative_unfrozen,ice_saturation,beta)
    if not np.all(np.isfinite([k,s,b])) or np.any((k<0)|(k>1)|(s<0)|(s>1)|(b<0)): raise ValueError('Invalid impedance parameters')
    return k*10.**(-b*s)

class EnthalpyCurve:
    """Monotone, bounded PCHIP on measured T support; constant sensible capacity.
    theta is liquid water volume per FIXED bulk volume, not gravimetric moisture.
    H(T)=C*(T-Tmin)+rho_w*L*(theta(T)-theta(Tmin)); J/m3.
    """
    def __init__(self,t,theta,capacity):
        self.t=np.asarray(t,float); self.theta=np.asarray(theta,float);self.capacity=float(capacity)
        if self.t.ndim!=1 or self.theta.shape!=self.t.shape or len(self.t)<2 or not np.all(np.isfinite([self.t,self.theta])) or not np.isfinite(capacity) or capacity<=0 or np.any(np.diff(self.t)<=0) or np.any(np.diff(self.theta)<0) or np.any((self.theta<0)|(self.theta>1)): raise ValueError('Require increasing T, nondecreasing liquid fraction, positive capacity')
        self.p=PchipInterpolator(self.t,self.theta,extrapolate=False)
    def liquid(self,t): return self.p(t)
    def latent_capacity(self,t): return RHO_W*L_F*self.p.derivative()(t)
    def apparent_capacity(self,t): return self.capacity+self.latent_capacity(t)
    def enthalpy(self,t): return self.capacity*(np.asarray(t)-self.t[0])+RHO_W*L_F*(self.p(t)-self.theta[0])
