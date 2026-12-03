"""Conservative cell-centred implicit heat equation in SI units, fixed water inventory."""
from dataclasses import dataclass
import numpy as np
from scipy.linalg import solve_banded
@dataclass(frozen=True)
class PhaseLaw:
    capacity: float=2e6
    latent: float=0.
    t_solid: float=-1.
    t_liquid: float=0.
    def __post_init__(self):
        if not np.isfinite([self.capacity,self.latent,self.t_solid,self.t_liquid]).all() or self.capacity<=0 or self.latent<0 or self.t_solid>=self.t_liquid: raise ValueError('invalid phase law')
    def fraction(self,t):
        x=np.clip((np.asarray(t)-self.t_solid)/(self.t_liquid-self.t_solid),0,1); return x*x*(3-2*x)
    def enthalpy(self,t): return self.capacity*np.asarray(t)+self.latent*self.fraction(t)
    def apparent_capacity(self,t):
        x=np.clip((np.asarray(t)-self.t_solid)/(self.t_liquid-self.t_solid),0,1);return self.capacity+self.latent*6*x*(1-x)/(self.t_liquid-self.t_solid)
class HeatColumn:
    def __init__(self,length,n,conductivity,law):
        if not np.isfinite(length) or length<=0 or int(n)!=n or n<2: raise ValueError('invalid grid')
        self.n=int(n); self.dx=length/self.n; self.z=(np.arange(self.n)+.5)*self.dx; self.length=length; self.law=law
        k=np.broadcast_to(np.asarray(conductivity,float),(self.n,)).copy()
        if not np.isfinite(k).all() or (k<=0).any(): raise ValueError('invalid conductivity')
        self.g=2*k[:-1]*k[1:]/(k[:-1]+k[1:])/self.dx; self.gl=2*k[0]/self.dx; self.gr=2*k[-1]/self.dx
    def divergence(self,t,left,right):
        q=self.g*(t[:-1]-t[1:]); ql=self.gl*(left-t[0]) if left is not None else 0.; qr=self.gr*(right-t[-1]) if right is not None else 0.
        return np.r_[ql,q]-np.r_[q,-qr],ql+qr
    def step(self,old,dt,left,right,rtol=1e-10,maxiter=80):
        old=np.asarray(old,float)
        if old.shape!=(self.n,) or not np.isfinite(old).all() or not np.isfinite(dt) or dt<=0 or any(v is not None and not np.isfinite(v) for v in (left,right)): raise ValueError('invalid state/boundary')
        h0=self.law.enthalpy(old); t=old.copy(); fac=dt/self.dx
        diag=np.r_[0.,self.g]+np.r_[self.g,0.]; diag[0]+=self.gl if left is not None else 0.; diag[-1]+=self.gr if right is not None else 0.
        ab=np.zeros((3,self.n)); ab[0,1:]=-fac*self.g; ab[2,:-1]=-fac*self.g
        def residual(x): return self.law.enthalpy(x)-h0-fac*self.divergence(x,left,right)[0]
        scale=max(1.,np.max(np.abs(h0)),np.max(np.abs(residual(t))))
        for it in range(maxiter):
            r=residual(t); norm=np.max(np.abs(r))
            if norm<=rtol*scale:
                delta=float(np.sum(self.law.enthalpy(t)-h0)*self.dx); influx=float(dt*self.divergence(t,left,right)[1]); return t,delta,influx,it
            ab[1]=self.law.apparent_capacity(t)+fac*diag
            dx=solve_banded((1,1),ab,-r,check_finite=False)
            for j in range(32):
                cand=t+dx*2.**(-j)
                if np.max(np.abs(residual(cand)))<norm: t=cand; break
            else: raise RuntimeError('Newton line search failed')
        raise RuntimeError('Newton failed to converge')
    def integrate(self,initial,times,left,right,substeps=1):
        times=np.asarray(times,float); left=np.asarray(left,float); right=np.asarray(right,float) if right is not None else None
        if len(times)<2 or not np.isfinite(times).all() or np.any(np.diff(times)<=0) or left.shape!=times.shape or (right is not None and right.shape!=times.shape) or int(substeps)!=substeps or substeps<1: raise ValueError('invalid time series')
        t=np.asarray(initial,float).copy(); out=[t.copy()]; energy=flux=absflux=maxerr=0.; maxit=0
        for i,dt in enumerate(np.diff(times)):
            for j in range(1,substeps+1):
                w=j/substeps; l=left[i]+w*(left[i+1]-left[i]); r=None if right is None else right[i]+w*(right[i+1]-right[i]); t,de,q,it=self.step(t,dt/substeps,l,r);energy+=de;flux+=q;absflux+=abs(q);maxerr=max(maxerr,abs(de-q));maxit=max(maxit,it)
            out.append(t.copy())
        return np.array(out),{'energy_change_J_m2':energy,'boundary_heat_J_m2':flux,'relative_energy_residual':abs(energy-flux)/max(1.,absflux),'max_step_residual_J_m2':maxerr,'max_newton_iterations':maxit}

class TabulatedPhaseLaw:
    """Use a monotone tabulated dimensionless liquid-fraction shape with prescribed latent inventory.
    Constant latent-fraction continuation outside tabulation is numerical only, not a validated SFCC extrapolation.
    """
    def __init__(self,t,fraction,capacity,latent):
        from scipy.interpolate import PchipInterpolator
        t=np.asarray(t,float); f=np.asarray(fraction,float)
        if t.ndim!=1 or len(t)<2 or f.shape!=t.shape or not np.isfinite(t).all() or not np.isfinite(f).all() or np.any(np.diff(t)<=0) or np.any(np.diff(f)<0) or np.any((f<0)|(f>1)) or not np.isfinite([capacity,latent]).all() or capacity<=0 or latent<0: raise ValueError('invalid tabulated phase law')
        self.t=t;self.capacity=capacity;self.latent=latent;self.p=PchipInterpolator(t,f,extrapolate=False);self.dp=self.p.derivative()
    def fraction(self,t): return self.p(np.clip(t,self.t[0],self.t[-1]))
    def enthalpy(self,t): return self.capacity*np.asarray(t)+self.latent*self.fraction(t)
    def apparent_capacity(self,t):
        t=np.asarray(t);return self.capacity+self.latent*np.where((t>=self.t[0])&(t<=self.t[-1]),self.dp(np.clip(t,self.t[0],self.t[-1])),0.)
