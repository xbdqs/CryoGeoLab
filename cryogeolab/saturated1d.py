"""Saturated 1D reference-volume thermo-poroelastic prototype (SI).
Equilibrium empirical ice mass fraction prescribed by T, separate phase
pressures via linearized GCC, fixed total stress, incompressible grains.
No cavitation, segregation, mechanical work or independent ice kinetics.
"""
from dataclasses import dataclass
import numpy as np
from scipy.optimize import root
from .hydrothermal1d import RHO, LF, CW, G, T0
from .thermal import RHO_I

@dataclass(frozen=True)
class SaturatedSoil:
    n0: float=.32
    modulus: float=30e6
    biot: float=1.
    load: float=0.
    kw: float=2.2e9
    ki: float=8.8e9
    ks: float=2e-8
    conductivity_solid: float=2.5
    capacity_solid: float=2.0e6
    freeze_scale: float=.15
    max_ice: float=.9
    rigid: bool=False
    def __post_init__(self):
        if not np.isfinite([self.n0,self.modulus,self.biot,self.load,self.kw,self.ki,self.ks,self.conductivity_solid,self.capacity_solid,self.freeze_scale,self.max_ice]).all() or not (0<self.n0<1 and 0<=self.biot<=1 and 0<=self.max_ice<1 and self.ks>=0 and min(self.modulus,self.kw,self.ki,self.conductivity_solid,self.capacity_solid,self.freeze_scale)>0): raise ValueError('material parameters')
    def state(self,p,t,check=True):
        p,t=np.broadcast_arrays(np.asarray(p,float),np.asarray(t,float))
        x=self.max_ice*(-np.expm1(-np.maximum(-t,0.)/self.freeze_scale))
        pi=RHO_I*(p/RHO-LF*np.minimum(t,0)/T0)
        rw=RHO*(1+p/self.kw); ri=RHO_I*(1+pi/self.ki)
        if np.any(rw<=0) or np.any(ri<=0): raise ValueError('density')
        vw=(1-x)/rw; vi=x/ri; v=vw+vi
        mix=(vw*p+vi*pi)/v
        e=np.zeros_like(p) if self.rigid else (self.biot*mix-self.load)/self.modulus
        J=1+e; pore=self.n0+e
        if np.any(pore<=0) or np.any(J<=0): raise ValueError('pore volume')
        m=pore/v; L=m*(1-x); I=m*x
        vl=L/rw; vii=I/ri; n=pore/J
        H=((1-self.n0)*self.capacity_solid+L*CW+I*2100.)*t+L*LF
        k=np.exp(((1-self.n0)*np.log(self.conductivity_solid)+vl*np.log(.57)+vii*np.log(2.2))/J)
        K=self.ks*(vl/pore)**3*(n/self.n0)**3*((1-self.n0)/(1-n))**2
        valid=(p>=-101325.)&(abs(e)<=.15)&(abs(p/self.kw)<=.05)&((x==0)|(abs(pi/self.ki)<=.05))
        if check and not np.all(valid):
            raise ValueError(f'outside saturated closure validity: min absolute pw={np.min(p)+101325.:.6g} Pa; max abs strain={np.max(abs(e)):.6g}; max abs density strain={max(np.max(abs(p/self.kw)),np.max(np.where(x>0,abs(pi/self.ki),0))):.6g}')
        return dict(p=p,t=t,pi=pi,x=x,rw=rw,ri=ri,m=m,L=L,I=I,vl=vl,vi=vii,J=J,n=n,e=e,mix=mix,H=H,k=k,K=K,valid=valid)

@dataclass(frozen=True)
class Boundary:
    temperature: float
    pressure: float|None=None # None: sealed; gauge Pa otherwise

class SaturatedColumn:
    def __init__(self,length,cells,soil=SaturatedSoil()):
        if length<=0 or cells<1: raise ValueError('geometry')
        self.length=length; self.cells=cells; self.soil=soil; self.dx=length/cells
    def flux(self,a,top,bottom):
        D=a['J']*self.dx; p=a['p']; t=a['t']; k=a['k']; K=a['K']; rw=a['rw']
        q=np.zeros(self.cells+1); f=q.copy()
        if self.cells>1:
            # resistance uses distances in current configuration, Darcy velocity m/s
            r=D[:-1]/(2*np.maximum(K[:-1],1e-300))+D[1:]/(2*np.maximum(K[1:],1e-300))
            v=np.where((K[:-1]>0)&(K[1:]>0),(p[:-1]-p[1:])/(RHO*G*r),0.); q[1:-1]=v*np.where(v>=0,rw[:-1],rw[1:])
            f[1:-1]=(t[:-1]-t[1:])/(D[:-1]/(2*k[:-1])+D[1:]/(2*k[1:]))+q[1:-1]*(LF+CW*np.where(v>=0,t[:-1],t[1:]))
        for j,b,s in [(0,top,1),(-1,bottom,-1)]:
            f[j]=s*2*k[j]*(b.temperature-t[j])/D[j]
            if b.pressure is not None:
                v=s*2*K[j]*(b.pressure-p[j])/(RHO*G*D[j]); inflow=s*v>=0
                q[j]=v*(RHO*(1+b.pressure/self.soil.kw) if inflow else rw[j]); f[j]+=q[j]*(LF+CW*(b.temperature if inflow else t[j]))
        return q,f
    def step(self,p,t,dt,top,bottom):
        old=self.soil.state(p,t); n=self.cells
        def unpack(y): return y[::2]*1e5,y[1::2]
        def residual(y):
            pp,tt=unpack(y); a=self.soil.state(pp,tt,check=False); q,f=self.flux(a,top,bottom)
            r=np.empty(2*n); r[::2]=(a['m']-old['m']-dt/self.dx*(q[:-1]-q[1:]))/10
            r[1::2]=(a['H']-old['H']-dt/self.dx*(f[:-1]-f[1:]))/1e7
            return r
        y=np.column_stack([p/1e5,t]).ravel(); sol=root(residual,y,method='hybr',options={'band':(3,3),'xtol':1e-10,'maxfev':300})
        err=float(np.max(abs(residual(sol.x))))
        if err>2e-9 or not np.isfinite(err): raise RuntimeError(f'nonlinear residual {err:g}')
        pp,tt=unpack(sol.x); a=self.soil.state(pp,tt); q,f=self.flux(a,top,bottom)
        return pp,tt,dt*(q[0]-q[-1]),dt*(f[0]-f[-1]),err
    def integrate(self,p,t,end,dt,boundary,outputs=None,min_dt=.05):
        p=np.broadcast_to(p,(self.cells,)).astype(float).copy();t=np.broadcast_to(t,(self.cells,)).astype(float).copy(); initial=self.soil.state(p,t)
        m0=initial['m'].sum()*self.dx; H0=initial['H'].sum()*self.dx; J0=initial['J'].sum()*self.dx
        time=0.; mass=heat=0.; accepted=rejected=0; records=[]; profiles=[]; maxerr=0.
        outputs=sorted(set([0.,float(end)]+list(outputs or [])))
        if outputs[0]<0 or outputs[-1]>end or dt<=0 or end<=0:raise ValueError('times')
        def store():
            a=self.soil.state(p,t); edges=np.r_[0,np.cumsum(a['J']*self.dx)]; rec=dict(time_s=time,water_kg_m2=a['m'].sum()*self.dx,ice_kg_m2=a['I'].sum()*self.dx,net_water_kg_m2=mass,net_heat_J_m2=heat,mass_residual_kg_m2=a['m'].sum()*self.dx-m0-mass,heat_residual_J_m2=a['H'].sum()*self.dx-H0-heat,heave_mm=(edges[-1]-J0)*1000,minimum_pw_pa=p.min(),maximum_pw_pa=p.max(),maximum_pi_pa=np.max(np.where(a['x']>0,a['pi'],0)),maximum_abs_strain=abs(a['e']).max(),accepted=accepted,rejected=rejected,max_nonlinear_residual=maxerr)
            records.append(rec)
            for j in range(self.cells):
                profiles.append(dict(time_s=time,cell=j,depth_ref_m=(j+.5)*self.dx,depth_m=(edges[j]+edges[j+1])/2,**{k:float(v[j]) for k,v in a.items()}))
        store()
        for target in outputs[1:]:
            while time<target-1e-9:
                step=min(dt,target-time)
                while True:
                    try: pp,tt,dm,dh,err=self.step(p,t,step,*boundary(time+step)); break
                    except (ValueError,RuntimeError,FloatingPointError) as exc:
                        rejected+=1; step*=.5
                        if step<min_dt: raise RuntimeError(f't={time:g}: {exc}') from exc
                p,t=pp,tt;time+=step;mass+=dm;heat+=dh;accepted+=1;maxerr=max(maxerr,err)
            time=target;store()
        return records,profiles
