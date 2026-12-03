"""Specimen-specific thaw compression law from v040, separate from coupled state.
Compression positive, strain in percentage points. No extrapolation by default.
This is a post-thaw load-stage relationship, not an ice-dependent kinetic law.
"""
from dataclasses import dataclass
import numpy as np
from .settlement_benchmark import fit_stage
@dataclass(frozen=True)
class ThawCompressionLaw:
    intercept_pct:float
    slope_pct:float
    p_min_kpa:float
    p_max_kpa:float
    def __post_init__(self):
        if not np.isfinite(list(vars(self).values())).all() or self.slope_pct<0 or not 0<self.p_min_kpa<self.p_max_kpa:raise ValueError('invalid thaw law')
    @classmethod
    def fit(cls,p,y):
        p,y=np.asarray(p,float),np.asarray(y,float)
        if p.shape!=y.shape or p.ndim!=1 or len(p)<2 or np.any(p<=0) or not np.isfinite([p,y]).all():raise ValueError('invalid stages')
        a,b=fit_stage('log',p,y);return cls(float(a),float(b),float(p.min()),float(p.max()))
    def strain_pct(self,p,*,allow_extrapolation=False):
        p=np.asarray(p,float)
        if not np.isfinite(p).all() or np.any(p<=0) or (not allow_extrapolation and np.any((p<self.p_min_kpa)|(p>self.p_max_kpa))):raise ValueError('pressure outside calibrated support')
        return self.intercept_pct+self.slope_pct*np.log(p/50.)
    def increment_pct(self,p0,p1,*,allow_extrapolation=False):
        if np.any(np.asarray(p1)<np.asarray(p0)):raise ValueError('unloading not defined')
        return self.strain_pct(p1,allow_extrapolation=allow_extrapolation)-self.strain_pct(p0,allow_extrapolation=allow_extrapolation)
