"""Pressure-head primary variable research prototype, with conservative storage.
Head is an equivalent unfrozen matric/pressure head, not a measured ice pressure.
Positive heads use a linear specific-storage approximation (water equivalent).
Rigid matrix/equal phase volumes; no ice segregation or mechanical closure.
"""
from dataclasses import dataclass
import numpy as np
from scipy.linalg import solve_banded
from numpy.polynomial.legendre import leggauss
from .hydrothermal1d import Soil, Boundary, BETA, RHO, LF, CW

@dataclass(frozen=True)
class PressureSoil(Soil):
    specific_storage: float=1e-4 # 1/m, illustrative
    def __post_init__(self):
        super().__post_init__()
        if not np.isfinite(self.specific_storage) or self.specific_storage<=0: raise ValueError('specific storage must be positive')
    def storage(self,h):
        h=np.asarray(h,float)
        return self.retention(h)+self.specific_storage*np.maximum(h,0.)
    def pressure_state(self,h,t):
        h,t=np.asarray(h,float),np.asarray(t,float)
        hl=h+BETA*np.minimum(t,0.)
        w=self.storage(h); l=self.storage(hl); ice=np.maximum(w-l,0.)
        se=np.clip((self.retention(hl)-self.residual)/(self.saturated-self.residual),0.,1.)
        with np.errstate(divide='ignore',invalid='ignore'):
            term=-np.expm1(self.m*np.log1p(-se**(1/self.m)))
        k=self.ks*np.sqrt(se)*term**2*10**(-self.impedance*ice/self.saturated)
        return w,l,ice,hl,k,self.capacity*t+RHO*LF*l
    def from_water(self,w):
        w=np.asarray(w,float)
        if np.any(w<=self.residual) or not np.isfinite(w).all():raise ValueError('water below residual')
        s=np.minimum((w-self.residual)/(self.saturated-self.residual),1.)
        return np.where(w>=self.saturated,(w-self.saturated)/self.specific_storage,-np.expm1(-np.log(s)/self.m)**(1/self.n)/self.alpha)

def logarithmic_mean(a,b):
    """Stable at equal positive arguments; zero limit if either argument is zero."""
    a,b=np.broadcast_arrays(np.asarray(a,float),np.asarray(b,float));out=np.zeros_like(a);m=(a>0)&(b>0)
    u=(np.log(b[m])-np.log(a[m]))/2
    ratio=np.divide(np.tanh(u),u,out=np.ones_like(u),where=u!=0)
    out[m]=.5*(a[m]+b[m])*ratio
    return out

class PressureColumn:
    def __init__(self,length,cells,soil=PressureSoil(),scheme='split_path',gravity=True,advection=True,order=12,variable='pressure'):
        if not np.isfinite(length) or length<=0 or int(cells)!=cells or cells<2:raise ValueError('grid')
        if scheme not in ('harmonic','arithmetic','geometric','logarithmic','path','split_path'):raise ValueError('scheme')
        if variable not in ('pressure','water'):raise ValueError('variable')
        self.soil=soil;self.n=int(cells);self.dz=length/cells;self.z=(np.arange(cells)+.5)*self.dz;self.scheme=scheme;self.gravity=float(gravity);self.advection=advection;self.variable=variable
        self.nodes,self.weights=leggauss(order)
    def mobility(self,a,b,ha,hb):
        # Signed log-coordinate quadrature permits positive liquid pressure heads.
        A=np.sign(ha)*np.log1p(np.abs(ha));B=np.sign(hb)*np.log1p(np.abs(hb));du=B-A
        u=(A[:,None]+B[:,None])/2+du[:,None]*self.nodes/2
        hh=np.sign(u)*np.expm1(np.abs(u));dh=hb-ha
        mask=np.abs(du)>1e-8
        frac=np.broadcast_to((self.nodes+1)/2,hh.shape).copy()
        frac[mask]=(hh[mask]-ha[mask,None])/dh[mask,None]
        hh[~mask]=ha[~mask,None]+dh[~mask,None]*frac[~mask]
        head=a[:,None]+(b-a)[:,None]*frac
        # Evaluate at independent total and liquid heads (split at T=0 in fluxes).
        w=self.soil.storage(head);l=self.soil.storage(hh);ice=np.maximum(w-l,0.)
        se=np.clip((self.soil.retention(hh)-self.soil.residual)/(self.soil.saturated-self.soil.residual),0,1)
        with np.errstate(divide='ignore',invalid='ignore'):
            term=-np.expm1(self.soil.m*np.log1p(-se**(1/self.soil.m)))
        k=self.soil.ks*np.sqrt(se)*term**2*10**(-self.soil.impedance*ice/self.soil.saturated)
        jac=np.ones_like(hh);jac[mask]=np.exp(np.abs(u[mask]))*du[mask,None]/dh[mask,None]
        return (k*jac)@self.weights/2
    def fluxes(self,h,t,top,bottom):
        w,l,i,hl,k,H=self.soil.pressure_state(h,t);a,b=k[:-1],k[1:]
        if self.scheme=='harmonic':kh=np.divide(2*a*b,a+b,out=np.zeros_like(a),where=a+b>0)
        elif self.scheme=='arithmetic':kh=(a+b)/2
        elif self.scheme=='geometric':kh=np.sqrt(a*b)
        elif self.scheme=='logarithmic':kh=logarithmic_mean(a,b)
        else:kh=self.mobility(h[:-1],h[1:],hl[:-1],hl[1:])
        qint=kh*(self.gravity-np.diff(hl)/self.dz)
        if self.scheme=='split_path':
            idx=np.flatnonzero(t[:-1]*t[1:]<0)
            if idx.size:
                f=-t[idx]/(t[idx+1]-t[idx]);mid=h[idx]+f*(h[idx+1]-h[idx]);k1=self.mobility(h[idx],mid,hl[idx],mid);k2=self.mobility(mid,h[idx+1],mid,hl[idx+1]);qint[idx]=self.gravity*(f*k1+(1-f)*k2)-(k1*(mid-hl[idx])+k2*(hl[idx+1]-mid))/self.dz
        q=np.r_[top.water_flux,qint,bottom.water_flux]
        lam=self.soil.conductivity
        f=np.r_[0 if top.temperature is None else 2*lam*(top.temperature-t[0])/self.dz,-lam*np.diff(t)/self.dz,0 if bottom.temperature is None else 2*lam*(t[-1]-bottom.temperature)/self.dz]
        if self.advection:
            def entry(b):
                x=b.inflow_temperature if b.inflow_temperature is not None else b.temperature
                if x is None:raise ValueError('inflow needs temperature')
                return x
            tu=np.where(qint>=0,t[:-1],t[1:]);f+=RHO*q*(LF+CW*np.r_[entry(top) if q[0]>0 else t[0],tu,entry(bottom) if q[-1]<0 else t[-1]])
        return q,f,w,H
    def step(self,h,t,dt,top,bottom,tol=1e-9,maxiter=65):
        h=np.asarray(h,float);t=np.asarray(t,float)
        if h.shape!=(self.n,) or t.shape!=h.shape or not np.isfinite(h).all() or not np.isfinite(t).all() or not np.isfinite(dt) or dt<=0:raise ValueError('invalid step')
        w0,_,_,_,_,H0=self.soil.pressure_state(h,t);C=self.soil.capacity;fac=dt/self.dz
        # Conservative explicit storage predictor only when a cell crosses saturation.
        # Helps Newton cross the retention/storage derivative kink; no clipping of the solution.
        q0,_,_,_=self.fluxes(h,t,top,bottom)
        wp=w0+fac*(q0[:-1]-q0[1:]); crossing=(w0<self.soil.saturated)&(wp>=self.soil.saturated)
        crossing|=(w0>=self.soil.saturated)&(wp<self.soil.saturated)&(wp>self.soil.residual)
        crossing &= (np.abs(h)<0.1) | (h>=0)
        guess=np.where(crossing,wp,w0)
        hguess=np.where(crossing,self.soil.from_water(guess),h)
        x=np.column_stack((np.arcsinh(hguess) if self.variable=='pressure' else guess,t)).ravel()
        def unpack(x):return (np.sinh(x[::2]) if self.variable=='pressure' else self.soil.from_water(x[::2])),x[1::2]
        def valid(x):
            return np.isfinite(x).all() and (np.max(np.abs(x[::2]))<40 if self.variable=='pressure' else np.all(x[::2]>self.soil.residual)) and np.max(np.abs(x[1::2]))<1e4
        def residual(x):
            a,b=unpack(x);q,f,w,H=self.fluxes(a,b,top,bottom)
            return np.column_stack(((w-w0-fac*(q[:-1]-q[1:]))/.1,(H-H0-fac*(f[:-1]-f[1:]))/C)).ravel()
        r=residual(x);backtracks=0
        for it in range(maxiter+1):
            norm=np.max(np.abs(r))
            if norm<tol:
                a,b=unpack(x);q,f,w,H=self.fluxes(a,b,top,bottom)
                return a.copy(),b.copy(),dict(water_change_m=float(np.sum(w-w0)*self.dz),water_boundary_m=float(dt*(q[0]-q[-1])),energy_change_J_m2=float(np.sum(H-H0)*self.dz),energy_boundary_J_m2=float(dt*(f[0]-f[-1])),iterations=it,steps=1,rejected_steps=0,backtracks=backtracks,min_dt_s=dt,max_residual=norm)
            if it==maxiter:break
            ab=np.zeros((7,len(x)))
            for v in (0,1):
                for color in range(3):
                    ids=2*np.arange(color,self.n,3)+v
                    if not len(ids):continue
                    d=np.full(len(ids),2e-6 if self.variable=='pressure' or v else 1e-7)
                    if v==0 and self.variable=='water':d=np.minimum(d,(x[ids]-self.soil.residual)*.25)
                    xp=x.copy();xm=x.copy();xp[ids]+=d;xm[ids]-=d;dr=residual(xp)-residual(xm)
                    for j,dd in zip(ids,d):
                        rows=np.arange(max(0,2*(j//2-1)),min(len(x),2*(j//2+2)));ab[3+rows-j,j]=dr[rows]/(2*dd)
            try:direction=solve_banded((3,3),ab,-r,check_finite=False)
            except np.linalg.LinAlgError as e:raise RuntimeError(f'singular Jacobian; residual={norm:.3g}') from e
            merit=np.linalg.norm(r)
            for j in range(32):
                y=x+direction*2.**(-j)
                if not valid(y):continue
                ry=residual(y)
                if np.isfinite(ry).all() and np.linalg.norm(ry)<merit*(1-1e-4*2.**(-j)):
                    x,r=y,ry;backtracks+=j;break
            else:raise RuntimeError(f'line search failed; residual={norm:.3g}; iter={it}')
        raise RuntimeError(f'Newton iteration limit; residual={norm:.3g}')
    def advance(self,h,t,dt,top,bottom,min_dt=7.5):
        try:return self.step(h,t,dt,top,bottom)
        except RuntimeError:
            if dt/2<min_dt:raise
            a,b,d1=self.advance(h,t,dt/2,top,bottom,min_dt);a,b,d2=self.advance(a,b,dt/2,top,bottom,min_dt)
            d={k:(max(d1[k],d2[k]) if k in ('iterations','max_residual') else min(d1[k],d2[k]) if k=='min_dt_s' else d1[k]+d2[k]) for k in d1};d['rejected_steps']+=1
            return a,b,d
