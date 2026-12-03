"""Open boundaries for rigid unsaturated four-phase model; z positive downward.
Head is equivalent unfrozen pressure head, not a liquid pressure or ice pressure.
Boundary head is a soil-face state in the same material, not a free-water reservoir.
"""
from dataclasses import dataclass
import numpy as np
from .dynamic1d import DynamicColumn
from .hydrothermal1d import Boundary, RHO, LF, CW

@dataclass(frozen=True)
class OpenBoundary:
    temperature: float | None = None
    mode: str = 'closed'
    water_flux: float = 0.
    head: float | None = None
    hydraulic_temperature: float | None = None
    inflow_temperature: float | None = None
    def __post_init__(self):
        if self.mode not in ('closed','flux','head','free_drainage'): raise ValueError('boundary mode')
        if any(x is not None and not np.isfinite(x) for x in (self.temperature,self.water_flux,self.head,self.hydraulic_temperature,self.inflow_temperature)): raise ValueError('nonfinite boundary')
        if self.mode!='flux' and self.water_flux!=0: raise ValueError('flux conflicts with mode')
        if self.mode=='head':
            if self.head is None or self.head>=0: raise ValueError('head must be strictly negative in rigid unsaturated mode')
            if self.hydraulic_temperature is None and self.temperature is None: raise ValueError('head needs hydraulic face temperature')
        elif self.head is not None or self.hydraulic_temperature is not None: raise ValueError('head state conflicts with mode')
    def as_closed(self): return Boundary(self.temperature)

class OpenColumn(DynamicColumn):
    def boundary_flux(self,b,h,t,side):
        if b.mode=='closed': return 0.
        if b.mode=='flux': return b.water_flux
        _,_,_,hl,k,_=self.soil.pressure_state(np.array([h]),np.array([t]))
        if b.mode=='free_drainage':
            if side!='bottom' or self.gravity!=1: raise ValueError('free drainage requires bottom boundary and gravity')
            return float(k[0])
        tb=b.hydraulic_temperature if b.hydraulic_temperature is not None else b.temperature
        _,_,_,hb,kb,_=self.soil.pressure_state(np.array([b.head]),np.array([tb]))
        # Half-cell harmonic mobility. It is an explicit boundary approximation,
        # independent of the interior scheme. No extrapolation to saturated state.
        kf=2*k[0]*kb[0]/(k[0]+kb[0]) if k[0]+kb[0]>0 else 0.
        grad=(hl[0]-hb[0])/(self.dz/2) if side=='top' else (hb[0]-hl[0])/(self.dz/2)
        return float(kf*(self.gravity-grad))
    def fluxes(self,h,t,top,bottom):
        # Calculate shared interior fluxes exactly as v0.8.6.
        if not isinstance(top,OpenBoundary) or not isinstance(bottom,OpenBoundary): raise ValueError('OpenBoundary required')
        q,f,w,H=super().fluxes(h,t,top.as_closed(),bottom.as_closed())
        q[0]=self.boundary_flux(top,h[0],t[0],'top');q[-1]=self.boundary_flux(bottom,h[-1],t[-1],'bottom')
        if self.advection:
            for i,b,enter in [(0,top,q[0]>0),(-1,bottom,q[-1]<0)]:
                temp=t[i]
                if enter:
                    temp=b.inflow_temperature if b.inflow_temperature is not None else b.temperature
                    if temp is None: raise ValueError('inflow needs explicit water temperature or thermal Dirichlet temperature')
                f[i]+=RHO*q[i]*(LF+CW*temp)
        return q,f,w,H
