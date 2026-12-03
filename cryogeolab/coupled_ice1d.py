"""Candidate unified matrix + segregated ice storage and thermal cross-flow.
Gauge pressure in matrix retention is unchanged. Thermal term is an independent
phenomenological cross coefficient, NOT an extra Clapeyron pressure. First-order
lagged segregation rates, fully implicit conservative mass/enthalpy step.
"""
from dataclasses import dataclass
import numpy as np
from scipy.optimize import root
from .unified1d import UnifiedSoil, UnifiedColumn, Boundary, RHO, RHO_I, LF, CW, T0
from .saturated1d import G
from .segregation1d import SegregationLaw
from .multiphase1d import fringe_integral, assign_cold_storage

@dataclass(frozen=True)
class IceOptions:
    cross: float=0.
    sp: float=0.
    melt_rate: float=.02
    reservoir_resistance: float=0. # s, additional hydraulic resistance
    def __post_init__(self):
        if not np.isfinite(list(vars(self).values())).all() or min(vars(self).values())<0: raise ValueError('ice options')

class CoupledIceColumn(UnifiedColumn):
    def __init__(self,length,cells,soil=UnifiedSoil(),options=IceOptions()):
        super().__init__(length,cells,soil); self.options=options
        self.law=SegregationLaw(sp=options.sp,melt_rate=options.melt_rate)
    def state(self,p,t,s,check=True):
        a=self.soil.state(p,t,check=check);s=np.broadcast_to(np.asarray(s,float),a['m'].shape)
        if np.any(s<0): raise ValueError('negative segregated ice')
        # Reference matrix volume remains independent of added segregated ice.
        v=s/RHO_I; j=a['J']+v
        a.update(matrix_J=a['J'],matrix_m=a['m'],matrix_I=a['I'],lens=s,lens_volume=v)
        a['k']=j/(a['J']/a['k']+v/2.2);a['K']=a['K']*(a['J']/j)**2
        a['J']=j;a['H']=a['H']+s*2100.*t;a['m']=a['m']+s;a['I']=a['I']+s
        a['bulk_strain']=j-1;a['bulk_n']=1-(1-self.soil.n0)/j
        if check and np.any(abs(j-1)>.15):raise ValueError('combined strain domain')
        return a
    def potential(self,p,t):
        return p+self.options.cross*RHO*LF/T0*np.minimum(t,0.)
    def flux(self,a,top,bottom):
        D=a['J']*self.dx;p=a['p'];t=a['t'];k=a['k'];K=a['K'];rw=a['rw'];phi=self.potential(p,t)
        q=np.zeros(self.cells+1);f=q.copy()
        if self.cells>1:
            r=D[:-1]/(2*np.maximum(K[:-1],1e-300))+D[1:]/(2*np.maximum(K[1:],1e-300))
            v=np.where((K[:-1]>0)&(K[1:]>0),(phi[:-1]-phi[1:])/(RHO*G*r),0.)
            q[1:-1]=v*np.where(v>=0,rw[:-1],rw[1:]);f[1:-1]=(t[:-1]-t[1:])/(D[:-1]/(2*k[:-1])+D[1:]/(2*k[1:]))+q[1:-1]*(LF+CW*np.where(v>=0,t[:-1],t[1:]))
        for j,b,sgn in [(0,top,1),(-1,bottom,-1)]:
            f[j]=sgn*2*k[j]*(b.temperature-t[j])/D[j]
            if b.pressure is not None and K[j]>0:
                r=D[j]/(2*K[j])+self.options.reservoir_resistance
                v=sgn*(self.potential(b.pressure,b.temperature)-phi[j])/(RHO*G*r);inflow=sgn*v>=0
                q[j]=v*(RHO*(1+b.pressure/self.soil.kw) if inflow else rw[j]);f[j]+=q[j]*(LF+CW*(b.temperature if inflow else t[j]))
        return q,f
    def increment(self,a,dt,top,bottom):
        edges=np.r_[0,np.cumsum(a['J']*self.dx)];z=(edges[:-1]+edges[1:])/2;t=a['t']
        rate=assign_cold_storage(fringe_integral(t,z,edges,(top.temperature,bottom.temperature),self.law,self.soil.load),t,z)
        growth=np.minimum(RHO*rate*dt/self.dx,.15*a['L'])
        melt=a['lens']*(-np.expm1(-self.options.melt_rate*np.maximum(t,0)*dt))
        return growth,melt
    def step_ice(self,p,t,s,dt,top,bottom):
        old=self.state(p,t,s);growth,melt=self.increment(old,dt,top,bottom);sn=s+growth-melt;n=self.cells
        def unpack(y):return y[::2]*1e5,y[1::2]
        def res(y):
            pp,tt=unpack(y);a=self.state(pp,tt,sn,False);q,f=self.flux(a,top,bottom)
            r=np.empty(2*n);r[::2]=(a['m']-old['m']-dt/self.dx*(q[:-1]-q[1:]))/10;r[1::2]=(a['H']-old['H']-dt/self.dx*(f[:-1]-f[1:]))/1e7;return r
        y=np.column_stack([p/1e5,t]).ravel();sol=root(res,y,method='hybr',options={'band':(3,3),'xtol':1e-10,'maxfev':400});err=float(np.max(abs(res(sol.x))))
        if not np.isfinite(err) or err>2e-9:raise RuntimeError(f'nonlinear residual {err:g}')
        pp,tt=unpack(sol.x);a=self.state(pp,tt,sn);q,f=self.flux(a,top,bottom)
        return pp,tt,sn,growth,melt,dt*(q[0]-q[-1]),dt*(f[0]-f[-1]),err
    def integrate(self,p,t,end,dt,boundary,outputs=None,min_dt=.05):
        p=np.broadcast_to(p,(self.cells,)).astype(float).copy();t=np.broadcast_to(t,(self.cells,)).astype(float).copy();s=np.zeros_like(p);g=s.copy();m=s.copy();a=self.state(p,t,s)
        m0=a['m'].sum()*self.dx;H0=a['H'].sum()*self.dx;J0=a['J'].sum()*self.dx
        time=mass=heat=0.;accepted=rejected=0;records=[];profiles=[];maxerr=0.
        targets=sorted(set([0.,float(end)]+list(outputs or [])))
        if targets[0]<0 or targets[-1]>end or dt<=0 or end<=0:raise ValueError('times')
        def store():
            a=self.state(p,t,s);edges=np.r_[0,np.cumsum(a['J']*self.dx)];records.append(dict(time_s=time,water_kg_m2=a['m'].sum()*self.dx,ice_kg_m2=a['I'].sum()*self.dx,matrix_ice_kg_m2=a['matrix_I'].sum()*self.dx,lens_kg_m2=s.sum()*self.dx,grown_kg_m2=g.sum()*self.dx,melted_kg_m2=m.sum()*self.dx,net_water_kg_m2=mass,net_heat_J_m2=heat,mass_residual_kg_m2=a['m'].sum()*self.dx-m0-mass,heat_residual_J_m2=a['H'].sum()*self.dx-H0-heat,heave_mm=(edges[-1]-J0)*1000,lens_mm=s.sum()*self.dx/RHO_I*1000,minimum_pw_pa=p.min(),min_saturation=a['S'].min(),max_abs_bulk_strain=abs(a['bulk_strain']).max(),warm_lens_kg_m2=s[t>0].sum()*self.dx,accepted=accepted,rejected=rejected,max_nonlinear_residual=maxerr))
            for j in range(self.cells):profiles.append(dict(time_s=time,cell=j,depth_m=(edges[j]+edges[j+1])/2,grown=g[j],melted=m[j],**{k:float(v[j]) for k,v in a.items()}))
        store()
        for target in targets[1:]:
            while time<target-1e-9:
                step=min(dt,target-time)
                while True:
                    try:pp,tt,sn,gg,mm,dm,dh,err=self.step_ice(p,t,s,step,*boundary(time+step));break
                    except (ValueError,RuntimeError,FloatingPointError) as exc:
                        rejected+=1;step*=.5
                        if step<min_dt:raise RuntimeError(f't={time:g}: {exc}') from exc
                p,t,s=pp,tt,sn;g+=gg;m+=mm;time+=step;mass+=dm;heat+=dh;accepted+=1;maxerr=max(maxerr,err)
            time=target;store()
        return records,profiles
