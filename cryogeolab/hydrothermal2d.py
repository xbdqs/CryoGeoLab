"""Rigid 2-D water-equivalent thermo-hydraulic FV prototype, x right/z up.
PressureSoil storage, equal phase volumes below saturation; positive heads use
linear specific storage, not a mechanical saturated closure. Unit section depth.
Water boundary flux in m/s inward, heat flux in W/m2 inward. Face rates in m2/s
and W/m. Diagonal anisotropy only; no gas, ice segregation or deformation.
"""
from dataclasses import dataclass
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve
from .heat2d import Grid2D, Boundary, SIDES, field
from .pressure1d import PressureSoil
from .hydrothermal1d import RHO, LF, CW

@dataclass(frozen=True)
class WaterBoundary:
    kind: str = 'flux'
    value: object = 0.
    temperature: object = None  # hydraulic face state for head; inlet T for flux


def harmonic(a,b):
    return np.divide(2*a*b,a+b,out=np.zeros_like(a),where=a+b>0)

class Hydrothermal2D:
    def __init__(self,grid,soil=PressureSoil(),kx_factor=1.,kz_factor=1.,thermal_x=None,thermal_z=None,gravity=True,advection=True,advection_scheme="upwind",kink_aware=False):
        self.grid,self.soil=grid,soil
        g=grid; self.gravity=float(gravity); self.advection=bool(advection)
        if advection_scheme not in ("upwind","centered"): raise ValueError("invalid advection scheme")
        self.advection_scheme=advection_scheme
        self.kink_aware=bool(kink_aware)
        self.mx=field(kx_factor,g.shape,'horizontal mobility multiplier',nonnegative=True)
        self.mz=field(kz_factor,g.shape,'vertical mobility multiplier',nonnegative=True)
        self.tx=field(soil.conductivity if thermal_x is None else thermal_x,g.shape,'horizontal conductivity',positive=True)
        self.tz=field(soil.conductivity if thermal_z is None else thermal_z,g.shape,'vertical conductivity',positive=True)
        self.ids=np.arange(g.nx*g.nz).reshape(g.shape)
        self.indices=dict(left=self.ids[:,0],right=self.ids[:,-1],bottom=self.ids[0,:],top=self.ids[-1,:])
        self.areas=dict(left=g.dz,right=g.dz,bottom=g.dx,top=g.dx)
        self.dist=dict(left=g.dx/2,right=g.dx/2,bottom=g.dz/2,top=g.dz/2)
        self.elev=dict(left=g.z,right=g.z,bottom=np.zeros(g.nx),top=np.full(g.nx,g.height))
        self.colors=(np.indices(g.shape)[1]+2*np.indices(g.shape)[0])%5
        # Same-color centers have disjoint five-point residual support.
        self.groups=[]
        for v in (0,1):
            for c in range(5):
                cells=self.ids[self.colors==c]; cols=[];rows=[];owners=[]
                for n,cell in enumerate(cells):
                    j,i=divmod(int(cell),g.nx)
                    for jj,ii in ((j,i),(j-1,i),(j+1,i),(j,i-1),(j,i+1)):
                        if 0<=jj<g.nz and 0<=ii<g.nx:
                            a=2*(jj*g.nx+ii);rows.extend((a,a+1));cols.extend((2*cell+v,)*2);owners.extend((n,n))
                self.groups.append((2*cells+v,np.array(rows,int),np.array(cols,int),np.array(owners,int)))
    def compile(self,water,heat):
        if (set(water)|set(heat))-set(SIDES): raise ValueError('unknown boundary')
        out={}
        for s in SIDES:
            idx=self.indices[s]; wb=water.get(s,WaterBoundary()); hb=heat.get(s,Boundary())
            if wb.kind not in ('head','flux') or hb.kind not in ('temperature','flux'):raise ValueError('unknown boundary kind')
            w=field(wb.value,idx.shape,s+' water'); h=field(hb.value,idx.shape,s+' heat')
            temp=field(wb.temperature,idx.shape,s+' inlet T') if wb.temperature is not None else (h if hb.kind=='temperature' else None)
            if wb.kind=='head' and temp is None:raise ValueError('head requires hydraulic face temperature')
            out[s]=(wb.kind,w,temp,hb.kind,h)
        return out
    def rates(self,h,t,bc):
        g=self.grid; w,l,i,hl,k,H=self.soil.pressure_state(h,t)
        qx=harmonic((k*self.mx)[:,:-1],(k*self.mx)[:,1:])*(hl[:,:-1]-hl[:,1:])*g.dz/g.dx
        qz=harmonic((k*self.mz)[:-1,:],(k*self.mz)[1:,:])*(hl[:-1,:]-hl[1:,:]-self.gravity*g.dz)*g.dx/g.dz
        fx=harmonic(self.tx[:,:-1],self.tx[:,1:])*(t[:,:-1]-t[:,1:])*g.dz/g.dx
        fz=harmonic(self.tz[:-1,:],self.tz[1:,:])*(t[:-1,:]-t[1:,:])*g.dx/g.dz
        if self.advection:
            ux=np.where(qx>=0,t[:,:-1],t[:,1:]) if self.advection_scheme=="upwind" else .5*(t[:,:-1]+t[:,1:])
            uz=np.where(qz>=0,t[:-1,:],t[1:,:]) if self.advection_scheme=="upwind" else .5*(t[:-1,:]+t[1:,:])
            fx+=RHO*qx*(LF+CW*ux)
            fz+=RHO*qz*(LF+CW*uz)
        qb={};fb={};zz=np.broadcast_to(g.z[:,None],g.shape).ravel()
        for s,(wt,wv,temp,ht,hv) in bc.items():
            idx=self.indices[s];tc=t.ravel()[idx];a=self.areas[s];d=self.dist[s]
            mf=(self.mx if s in ('left','right') else self.mz).ravel()[idx]
            kt=(self.tx if s in ('left','right') else self.tz).ravel()[idx]
            if wt=='head':
                _,_,_,hb,kb,_=self.soil.pressure_state(wv,temp)
                q=harmonic(k.ravel()[idx]*mf,kb*mf)*(hb-hl.ravel()[idx]+self.gravity*(self.elev[s]-zz[idx]))*a/d
            else:q=wv*a
            f=kt*(hv-tc)*a/d if ht=='temperature' else hv*a
            if self.advection:
                if temp is None and np.any(q>0):raise ValueError('inflow needs water temperature')
                f=f+RHO*q*(LF+CW*np.where(q>0,temp if temp is not None else tc,tc))
            qb[s]=q;fb[s]=f
        return qx,qz,fx,fz,qb,fb,w,l,i,H
    def net(self,x,z,b):
        out=np.zeros(self.grid.shape);out[:,:-1]-=x;out[:,1:]+=x;out[:-1,:]-=z;out[1:,:]+=z
        for s in SIDES:out.ravel()[self.indices[s]]+=b[s]
        return out
    def jacobian(self,residual,x):
        vals=[];rows=[];cols=[]
        for ids,rr,cc,owners in self.groups:
            if not len(ids):continue
            d=np.full(len(ids),2e-6);xp=x.copy();xm=x.copy()
            plus=d.copy();minus=d.copy()
            if self.kink_aware:
                near=np.abs(x[ids])<d
                plus[near & (x[ids]<0)]=0.
                minus[near & (x[ids]>=0)]=0.
            xp[ids]+=plus;xm[ids]-=minus
            dr=residual(xp)-residual(xm);vals.extend(dr[rr]/((plus+minus)[owners]));rows.extend(rr);cols.extend(cc)
        J=coo_matrix((vals,(rows,cols)),shape=(len(x),len(x))).tocsc()
        return J
    def step(self,h,t,dt,water=None,heat=None,water_source=0.,heat_source=0.,tol=1e-9,maxiter=65,old_storage=None):
        g=self.grid;h=field(h,g.shape,'head');t=field(t,g.shape,'temperature')
        if not np.isfinite(dt) or dt<=0 or not np.isfinite(tol) or tol<=0 or maxiter<1:raise ValueError('invalid solver controls')
        bc=self.compile(water or {},heat or {}); sw=field(water_source,g.shape,'water source');sh=field(heat_source,g.shape,'heat source')
        w0,_,_,_,_,H0=self.soil.pressure_state(h,t);fac=dt/g.volume;C=self.soil.capacity
        if old_storage is not None:
            w0,H0=(field(v,g.shape,"old storage") for v in old_storage)
        hguess=h
        if self.kink_aware and old_storage is None:
            qx,qz,_,_,qb,*_=self.rates(h,t,bc)
            wp=w0+fac*self.net(qx,qz,qb)+dt*sw
            crossing=((w0<self.soil.saturated)&(wp>=self.soil.saturated))|((w0>=self.soil.saturated)&(wp<self.soil.saturated)&(wp>self.soil.residual))
            crossing&=(np.abs(h)<.1)|(h>=0)
            guess=np.where(crossing,wp,w0)
            hguess=np.where(crossing,self.soil.from_water(guess),h)
        x=np.column_stack((np.arcsinh(hguess).ravel(),t.ravel())).ravel()
        def unpack(x):return np.sinh(x[::2]).reshape(g.shape),x[1::2].reshape(g.shape)
        def residual(x):
            a,b=unpack(x);qx,qz,fx,fz,qb,fb,w,l,i,H=self.rates(a,b,bc)
            return np.column_stack(((w-w0-fac*self.net(qx,qz,qb)-dt*sw).ravel()/.1,(H-H0-fac*self.net(fx,fz,fb)-dt*sh).ravel()/C)).ravel()
        r=residual(x);back=0
        for it in range(maxiter+1):
            norm=float(np.max(np.abs(r)))
            if norm<tol:
                a,b=unpack(x);qx,qz,fx,fz,qb,fb,w,l,i,H=self.rates(a,b,bc)
                dw=float((w-w0).sum()*g.volume);de=float((H-H0).sum()*g.volume)
                bw={f'water_{s}':float(dt*qb[s].sum()) for s in SIDES};bh={f'heat_{s}':float(dt*fb[s].sum()) for s in SIDES}
                ws=float(dt*sw.sum()*g.volume);hs=float(dt*sh.sum()*g.volume)
                return a.copy(),b.copy(),dict(water_change=dw,energy_change=de,water_source=ws,heat_source=hs,**bw,**bh,water_residual=dw-sum(bw.values())-ws,heat_residual=de-sum(bh.values())-hs,max_residual=norm,iterations=it,backtracks=back)
            if it==maxiter:break
            J=self.jacobian(residual,x)
            direction=spsolve(J,-r);merit=np.linalg.norm(r)
            for j in range(32):
                y=x+direction*2.**(-j)
                if not np.isfinite(y).all() or np.max(np.abs(y[::2]))>=40 or np.max(np.abs(y[1::2]))>=1e4:continue
                ry=residual(y)
                if np.isfinite(ry).all() and np.linalg.norm(ry)<merit*(1-1e-4*2.**(-j)):
                    x,r=y,ry;back+=j;break
            else:raise RuntimeError(f'2D TH line search failed: {norm:.3g}')
        raise RuntimeError(f'2D TH iteration limit: {norm:.3g}')
