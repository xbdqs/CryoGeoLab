"""Lagrangian 1-D thermo-hydro-mechanical research prototype.
Reference area fixed, incompressible grains, quasi-static prescribed uniform total
stress, no body-force stress increment. Equivalent unfrozen head is a stress
proxy, NOT ice pressure. Reversible eigenstrain is an assumed accommodation law.
Thermal enthalpy balance excludes mechanical work/dissipation; no ice lenses.
"""
from dataclasses import dataclass
import numpy as np
from scipy.linalg import solve_banded
from .dynamic1d import DynamicSoil
from .thermal import phase_volumes, thermal_mixing, sensible_capacity, RHO_I
from .hydrothermal1d import RHO, LF, CW, G, BETA
from .open1d import OpenBoundary

@dataclass(frozen=True)
class MechanicalLaw:
    modulus_pa: float=2e6
    biot: float=.6
    eigen_factor: float=.5
    load_pa: float=0.
    permeability_feedback: bool=True
    rigid: bool=False
    def __post_init__(self):
        if not np.isfinite([self.modulus_pa,self.biot,self.eigen_factor,self.load_pa]).all() or self.modulus_pa<=0 or not 0<=self.biot<=1 or not 0<=self.eigen_factor<=1 or self.load_pa<0: raise ValueError('invalid mechanical parameters')

class MaterialState:
    def __init__(self,soil,law,reference_head):
        self.base=soil; self.law=law; self.h0=np.asarray(reference_head,float)
        self.capacity=soil.capacity
    def strain_response(self,ds,mech,a,boundary):
        e=np.zeros_like(ds) if self.law.rigid else (mech+a*(self.base.saturated-self.base.residual))/(1-a)
        return e,np.zeros_like(e)
    def state(self,h,t,h0=None):
        boundary=h0 is not None; s=self.base; m=self.law; h,t=np.broadcast_arrays(np.asarray(h,float),np.asarray(t,float)); h0=self.h0 if h0 is None else h0
        if not np.isfinite(h).all() or not np.isfinite(t).all() or np.any(h>=0):raise ValueError('strictly unsaturated head required')
        hl=h+BETA*np.minimum(t,0.)
        def sat(a):return (1+(s.alpha*np.maximum(-a,0))**s.n)**(-s.m)
        sh,sl=sat(h),sat(hl); ds=sh-sl
        a=m.eigen_factor*(RHO/RHO_I-1)*ds
        # W_ref=r0+(n0+e-r0)*S(h); ice_ref=(n0+e-r0)*ds.
        # e = -load/M + b*rho*g*(h-h0)/M + eigen_factor*ice_ref*(rho_w/rho_i-1)
        mech=(m.biot*RHO*G*(h-h0)-m.load_pa)/m.modulus_pa
        e,plastic=self.strain_response(ds,mech,a,boundary)
        J=1+e; pore=s.saturated+e
        if np.any(abs(e)>.15) or np.any(pore<=s.residual):raise ValueError('strain or pore space outside prototype domain')
        W=s.residual+(pore-s.residual)*sh; L=s.residual+(pore-s.residual)*sl; I=W-L
        n=pore/J; f=phase_volumes(n,W/J,L/J)
        k=thermal_mixing(f,np.array([s.solid_k,.6,2.2,.025]),s.mixing)
        C=sensible_capacity(f,np.array([s.solid_c,RHO*CW,RHO_I*s.ice_c,1200.]))
        with np.errstate(divide='ignore',invalid='ignore'):
            term=-np.expm1(s.m*np.log1p(-sl**(1/s.m)))
        ks=s.ks*((n/s.saturated)**3*((1-s.saturated)/(1-n))**2 if m.permeability_feedback else 1.)
        K=ks*np.sqrt(sl)*term**2*10**(-s.impedance*I/pore)
        H=J*(C if s.dynamic_c else s.capacity)*t+RHO*LF*L
        if not s.dynamic_k:k=np.full_like(h,s.conductivity)
        eigen=m.eigen_factor*(RHO/RHO_I-1)*I if not m.rigid else np.zeros_like(h)
        stress=-m.modulus_pa*(e-eigen+plastic)+m.biot*RHO*G*(h-h0) if not m.rigid else np.full_like(h,np.nan)
        return dict(W=W,L=L,I=I,H=H,hl=hl,K=K,k=k,C=C,J=J,e=e,n=n,f=f,eigen=eigen,stress=stress,plastic=plastic)
    def pressure_state(self,h,t):
        a=self.state(h,t);return tuple(a[k] for k in ('W','L','I','hl','K','H'))

class MechanicalColumn:
    def __init__(self,length,cells,soil,law,reference_head,gravity=True,advection=True):
        if length<=0 or cells<2 or int(cells)!=cells:raise ValueError('grid')
        self.n=int(cells); self.dz=length/cells;self.z=(np.arange(cells)+.5)*self.dz
        self.soil=MaterialState(soil,law,np.broadcast_to(reference_head,(cells,)).copy());self.gravity=float(gravity);self.advection=advection
    def geometry(self,a):
        edges=np.r_[0,np.cumsum(a['J']*self.dz)];return (edges[:-1]+edges[1:])/2,edges
    def fluxes(self,h,t,top,bottom):
        a=self.soil.state(h,t);D=a['J']*self.dz;K=a['K'];k=a['k'];hl=a['hl'];distance=(D[:-1]+D[1:])/2
        # Weighted two-half-cell series resistances; relative Darcy flux in current geometry.
        mob=distance/(D[:-1]/(2*K[:-1])+D[1:]/(2*K[1:]));q=np.r_[0.,mob*(self.gravity-np.diff(hl)/distance),0.]
        f=np.r_[0.,-np.diff(t)/(D[:-1]/(2*k[:-1])+D[1:]/(2*k[1:])),0.]
        for i,b,sign in [(0,top,1),(-1,bottom,-1)]:
            if b.temperature is not None:f[i]=sign*2*k[i]*(b.temperature-t[i])/D[i]
            if b.mode=='flux':q[i]=b.water_flux
            elif b.mode=='free_drainage':
                if i!=-1 or self.gravity!=1:raise ValueError('free drainage requires lower boundary and gravity')
                q[i]=K[i]
            elif b.mode=='head':
                tb=b.hydraulic_temperature if b.hydraulic_temperature is not None else b.temperature
                # Reservoir soil-face state uses boundary-adjacent reference head.
                aa=self.soil.state(np.array([b.head]),np.array([tb]),self.soil.h0[i]);kb=aa['K'][0];kf=2*K[i]*kb/(K[i]+kb)
                q[i]=kf*(self.gravity-sign*(hl[i]-aa['hl'][0])/(D[i]/2))
        if self.advection:
            tu=np.r_[t[0],np.where(q[1:-1]>=0,t[:-1],t[1:]),t[-1]]
            for i,b,enter in [(0,top,q[0]>0),(-1,bottom,q[-1]<0)]:
                if enter:
                    tv=b.inflow_temperature if b.inflow_temperature is not None else b.temperature
                    if tv is None:raise ValueError('inflow needs temperature')
                    tu[i]=tv
            f+=RHO*q*(LF+CW*tu)
        return q,f,a['W'],a['H']
    def step(self,h,t,dt,top,bottom,tol=1e-8,maxiter=65):
        h,t=np.asarray(h,float),np.asarray(t,float)
        if h.shape!=(self.n,) or t.shape!=h.shape or dt<=0 or not np.isfinite(dt):raise ValueError('step')
        old=self.soil.state(h,t);x=np.column_stack((np.arcsinh(h),t)).ravel();fac=dt/self.dz;C=self.soil.capacity
        def unpack(x):return np.sinh(x[::2]),x[1::2]
        def res(x):
            q,f,W,H=self.fluxes(*unpack(x),top,bottom)
            return np.column_stack(((W-old['W']-fac*(q[:-1]-q[1:]))/.1,(H-old['H']-fac*(f[:-1]-f[1:]))/C)).ravel()
        r=res(x);backs=0
        for it in range(maxiter+1):
            norm=abs(r).max()
            if norm<tol:
                h,t=unpack(x);q,f,W,H=self.fluxes(h,t,top,bottom)
                return h,t,dict(water_change_m=float((W-old['W']).sum()*self.dz),water_boundary_m=float(dt*(q[0]-q[-1])),energy_change_J_m2=float((H-old['H']).sum()*self.dz),energy_boundary_J_m2=float(dt*(f[0]-f[-1])),max_residual=float(norm),iterations=it,backtracks=backs)
            if it==maxiter:break
            ab=np.zeros((7,len(x)))
            for v in (0,1):
                for color in range(3):
                    ids=2*np.arange(color,self.n,3)+v
                    if not len(ids):continue
                    d=2e-6;xp=x.copy();xm=x.copy();xp[ids]+=d;xm[ids]-=d
                    try: dr=(res(xp)-res(xm))/(2*d)
                    except ValueError:raise RuntimeError('Jacobian trial outside physical domain')
                    for j in ids:
                        rows=np.arange(max(0,2*(j//2-1)),min(len(x),2*(j//2+2)));ab[3+rows-j,j]=dr[rows]
            try:p=solve_banded((3,3),ab,-r)
            except (ValueError,np.linalg.LinAlgError) as exc:raise RuntimeError('Jacobian failure') from exc
            merit=np.linalg.norm(r)
            for j in range(32):
                y=x+p*2.**(-j)
                if not np.isfinite(y).all() or np.any(y[::2]>=0) or np.max(abs(y[::2]))>20:continue
                try:ry=res(y)
                except ValueError:continue
                if np.linalg.norm(ry)<merit*(1-1e-4*2.**(-j)):x,r=y,ry;backs+=j;break
            else:raise RuntimeError(f'line search failed; residual={norm:.3g}; iter={it}')
        raise RuntimeError(f'Newton iteration limit; residual={norm:.3g}')
