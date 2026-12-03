"""Experimental head-path mobility quadrature, retaining the legacy closure.
For a linear liquid-head path the isothermal zero-gravity flux is the
Kirchhoff integral. In non-isothermal conditions this is a closure hypothesis.
"""
import numpy as np
from numpy.polynomial.legendre import leggauss
from .hydrothermal1d import Column, BETA

class FaceColumn(Column):
    def __init__(self,*args,scheme='path',order=12,**kw):
        super().__init__(*args,**kw)
        if scheme not in ('harmonic','arithmetic','geometric','logarithmic','path','split_path'): raise ValueError('unknown scheme')
        if int(order)!=order or order<2: raise ValueError('quadrature order')
        self.scheme=scheme; self.nodes,self.weights=leggauss(order)
    def mobility(self,a,b,ha,hb):
        # a,b total-water head endpoints; ha,hb liquid-head endpoints.
        # Integrate in log(1 - h_l) to resolve high gradients near saturation.
        A=np.log1p(-ha); B=np.log1p(-hb)
        u=(A[:,None]+B[:,None])/2+(B-A)[:,None]*self.nodes/2
        hh=-np.expm1(u)
        # interpolation fraction calculated stably even as endpoint heads approach equality
        du=B-A
        frac=np.broadcast_to((self.nodes+1)/2,hh.shape).copy()
        mask=np.abs(du)>1e-9
        frac[mask]=np.expm1(u[mask]-A[mask,None])/np.expm1(du[mask,None])
        total=self.soil.retention(a[:,None]+(b-a)[:,None]*frac)
        liquid=self.soil.retention(hh); ice=np.maximum(total-liquid,0)
        se=(liquid-self.soil.residual)/(self.soil.saturated-self.soil.residual)
        k=self.soil.ks*np.sqrt(se)*(-np.expm1(self.soil.m*np.log1p(-np.minimum(se**(1/self.soil.m),1-1e-15))))**2*10**(-self.soil.impedance*ice/self.soil.saturated)
        # normalized Jacobian of the log-head coordinate
        jac=np.ones_like(hh);jac[mask]=np.exp(u[mask]-A[mask,None])*du[mask,None]/np.expm1(du[mask,None])
        return (k*jac)@self.weights/2
    def face_mobility(self,w,t,h,k):
        if self.scheme=='harmonic':return np.divide(2*k[:-1]*k[1:],k[:-1]+k[1:],out=np.zeros(self.n-1),where=k[:-1]+k[1:]>0)
        if self.scheme=='arithmetic':return (k[:-1]+k[1:])/2
        if self.scheme=='geometric':return np.sqrt(k[:-1]*k[1:])
        if self.scheme=='logarithmic':
            a,b=k[:-1],k[1:];out=np.zeros_like(a);mask=(a>0)&(b>0);d=np.log(b[mask])-np.log(a[mask]);out[mask]=np.divide(b[mask]-a[mask],d,out=(a[mask]+b[mask])/2,where=np.abs(d)>1e-8);return out
        a=self.soil.head(w); result=self.mobility(a[:-1],a[1:],h[:-1],h[1:])
        return result
    def fluxes(self,w,t,top,bottom):
        if self.scheme=='harmonic':return super().fluxes(w,t,top,bottom)
        l,i,h,k,H=self.soil.state(w,t)
        kh=self.face_mobility(w,t,h,k); grad=np.diff(h)
        qint=kh*(self.gravity-grad/self.dz)
        if self.scheme=='split_path':
            cross=(t[:-1]*t[1:]<0); idx=np.flatnonzero(cross)
            if idx.size:
                a=self.soil.head(w); f=-t[idx]/(t[idx+1]-t[idx]); mid=a[idx]+f*(a[idx+1]-a[idx]);
                k1=self.mobility(a[idx],mid,h[idx],mid);k2=self.mobility(mid,a[idx+1],mid,h[idx+1]);
                qint[idx]=self.gravity*(f*k1+(1-f)*k2)-(k1*(mid-h[idx])+k2*(h[idx+1]-mid))/self.dz
        q=np.r_[top.water_flux,qint,bottom.water_flux]
        f=np.r_[0. if top.temperature is None else 2*self.soil.conductivity*(top.temperature-t[0])/self.dz,-self.soil.conductivity*np.diff(t)/self.dz,0. if bottom.temperature is None else 2*self.soil.conductivity*(t[-1]-bottom.temperature)/self.dz]
        if self.advection:
            from .hydrothermal1d import RHO,LF,CW
            tu=np.where(q[1:-1]>=0,t[:-1],t[1:]);
            def entry(b):
                if b.inflow_temperature is not None:return b.inflow_temperature
                if b.temperature is not None:return b.temperature
                raise ValueError('inflow needs temperature')
            ta=entry(top) if q[0]>0 else t[0];tb=entry(bottom) if q[-1]<0 else t[-1]
            f+=RHO*q*(LF+CW*np.r_[ta,tu,tb])
        return q,f,H
