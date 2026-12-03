"""v0.9.3: conservative fringe integration, lens-collapse and pressure diagnostics.
Pressure diagnostics do not alter Richards closure. Confined saturated cell is
an independent prescribed-phase-fraction constitutive calculation, not a PDE.
"""
from dataclasses import dataclass
from copy import copy
import numpy as np
from scipy.optimize import brentq
from .hydrothermal1d import RHO,LF,G,T0,CW
from .thermal import RHO_I
from .segregation1d import SegregationColumn,SegregationMaterial,SegregationLaw


def ice_pressure(pw,t):
    """Linearized generalized Clapeyron, gauge Pa, pure water, Celsius."""
    return RHO_I*(np.asarray(pw)/RHO-LF*np.asarray(t)/T0)


def pressure_diagnostics(h,t,a,load,biot=.6,tensile_pa=10000.):
    t=np.asarray(t);pw=RHO*G*a['hl'];pi=ice_pressure(pw,t)
    pore=a['f'][...,1:];chi=pore/pore.sum(axis=-1,keepdims=True)
    active=(t<0)&(a['I']>1e-12)
    pe=chi[...,0]*pw+chi[...,1]*np.where(active,pi,0.)
    return dict(pw_pa=pw,pi_pa=np.where(active,pi,np.nan),candidate_effective_pa=load-biot*pe,
                lens_margin_pa=np.where(active,pi-load-tensile_pa,np.nan),
                clapeyron_residual_J_kg=np.where(active,pi/RHO_I-pw/RHO+LF*t/T0,np.nan))


def fringe_integral(t,z,edges,boundary,law,load):
    """Integral of SP_eff*(positive gradient)^2*beta temperature weight.
    Piecewise linear T between centers and boundary values; split at cell edges.
    Returns average per reference thickness only after division by reference dz.
    """
    t=np.asarray(t);z=np.asarray(z);edges=np.asarray(edges);n=len(t)
    if len(edges)!=n+1 or len(z)!=n or np.any(np.diff(edges)<=0) or np.any(z<=edges[:-1]) or np.any(z>=edges[1:]):raise ValueError('invalid geometry')
    zz=np.r_[edges[0],z,edges[-1]];tt=np.r_[boundary[0],t,boundary[1]]
    grad=np.diff(tt)/np.diff(zz)
    def F(v):
        x=np.clip((v-law.cold)/(law.warm-law.cold),0.,1.);return x*x*(3.-2.*x)
    # Each cell center lies between its own two edges. Left and right segment
    # gradients may differ on nonuniform current grids.
    tl=t-grad[:-1]*(z-edges[:-1]);tr=t+grad[1:]*(edges[1:]-z)
    return law.effective_sp(load)*(np.maximum(grad[:-1],0)*(F(t)-F(tl))+np.maximum(grad[1:],0)*(F(tr)-F(t)))


def assign_cold_storage(rate,t,z):
    """Project subcell generation in warm-centered cells to nearest cold center.
    If no cold center exists the unresolved source is omitted, not created in a
    warm cell. This is a storage projection, not a physical lens location.
    """
    rate=np.asarray(rate).copy();t=np.asarray(t);z=np.asarray(z);cold=np.flatnonzero(t<0)
    for j in np.flatnonzero((t>=0)&(rate>0)):
        if len(cold):rate[cold[np.argmin(abs(z[cold]-z[j]))]]+=rate[j]
        rate[j]=0.
    return rate


@dataclass(frozen=True)
class MultiphaseOptions:
    integrated_fringe:bool=True
    lens_collapse_fraction:float=0.
    resistance_s:float=0. # hypothetical distributed interface resistance at full lens fraction
    def __post_init__(self):
        if not np.isfinite([self.lens_collapse_fraction,self.resistance_s]).all() or not 0<=self.lens_collapse_fraction<=1 or self.resistance_s<0:raise ValueError('options')


class MultiphaseMaterial(SegregationMaterial):
    def __init__(self,soil,law,h0,collapse,segregation,options):
        super().__init__(soil,law,h0,collapse,segregation);self.options=options
    @property
    def extra_collapse(self):return self.options.lens_collapse_fraction*RHO/RHO_I*self.lens_melted
    def strain_response(self,ds,mech,a,boundary):
        if boundary or self.previous_ice is None:return super().strain_response(ds,mech,a,boundary)
        e,p=super().strain_response(ds,mech-self.extra_collapse,a,boundary)
        return e,p+self.extra_collapse
    def state(self,h,t,h0=None):
        a=super().state(h,t,h0)
        a['lens_collapse']=np.zeros_like(a['W']) if h0 is not None else self.extra_collapse.copy()
        return a
    def committed(self,h,t):
        new=super().committed(h,t);new.permanent=new.permanent-new.extra_collapse;return new


class MultiphaseColumn(SegregationColumn):
    def __init__(self,length,cells,soil,law,reference_head,collapse,segregation=SegregationLaw(),options=MultiphaseOptions(),gravity=False,advection=True):
        super().__init__(length,cells,soil,law,reference_head,collapse,segregation,gravity,advection)
        self.soil=MultiphaseMaterial(soil,law,self.soil.h0,collapse,segregation,options)
    def growth_increment(self,a,t,z,edges,tt,grad,dt):
        if not self.soil.options.integrated_fringe:return super().growth_increment(a,t,z,edges,tt,grad,dt)
        return assign_cold_storage(fringe_integral(t,z,edges,(tt[0],tt[-1]),self.soil.segregation,self.soil.law.load_pa),t,z)*dt/self.dz
    def prepare_transfer(self,new,mat,growth,melt):
        # The trial local state must include collapse before enthalpy inversion.
        new.lens_melted=mat.lens_melted+melt
    def fluxes(self,h,t,top,bottom):
        q,f,W,H=super().fluxes(h,t,top,bottom);r=self.soil.options.resistance_s
        if r:
            a=self.soil.state(h,t);D=a['J']*self.dz;K=a['K'];base=D[:-1]/(2*K[:-1])+D[1:]/(2*K[1:]);frac=(RHO/RHO_I)*a['lens']/a['J'];extra=r*(frac[:-1]+frac[1:])/2
            old=q[1:-1].copy();q[1:-1]*=base/(base+extra)
            if self.advection:f[1:-1]+=RHO*(q[1:-1]-old)*(LF+CW*np.where(old>=0,t[:-1],t[1:]))
        return q,f,W,H


def saturated_cell(t,ice_mass_fraction,n0=.45,modulus_pa=5e6,load_increment_pa=0.,rigid=False,biot=1.,kw=2.2e9,ki=8.8e9):
    """Closed saturated cell: prescribed ice mass fraction and T, compressible
    phases, incompressible grains, fixed area; initial p=0. Uses linearized GCC
    and density law, volume-fraction pressure weighting. No kinetic prediction.
    Negative absolute liquid pressure flagged (not corrected by clipping).
    """
    x=ice_mass_fraction
    if not np.isfinite([t,x,n0,modulus_pa,load_increment_pa,biot,kw,ki]).all() or not 0<x<1 or not 0<n0<1 or t>0 or min(modulus_pa,kw,ki)<=0 or not 0<=biot<=1:raise ValueError('saturated two-phase parameters')
    m=RHO*n0
    def state(p):
        pi=float(ice_pressure(p,t));rw=RHO*(1+p/kw);ri=RHO_I*(1+pi/ki)
        vw=m*(1-x)/rw;vi=m*x/ri;mix=(vw*p+vi*pi)/(vw+vi)
        e=0. if rigid else (biot*mix-load_increment_pa)/modulus_pa
        return vw,vi,pi,mix,e
    def residual(p):
        vw,vi,_,_,e=state(p);return vw+vi-n0-e
    p=brentq(residual,-2e8,5e8,xtol=1e-7);vw,vi,pi,mix,e=state(p)
    return dict(T_C=t,ice_mass_fraction=x,rigid=rigid,modulus_pa=modulus_pa,load_increment_pa=load_increment_pa,pw_pa=p,pi_pa=pi,mixed_pressure_pa=mix,strain=e,water_volume_ref=vw,ice_volume_ref=vi,volume_residual=residual(p),clapeyron_residual_J_kg=pi/RHO_I-p/RHO+LF*t/T0,negative_absolute_water_pressure=bool(p+101325<0),small_strain_valid=bool(abs(e)<=.15),linear_compressibility_valid=bool(max(abs(p/kw),abs(pi/ki))<=.05))
