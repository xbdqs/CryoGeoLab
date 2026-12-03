"""Conservative distributed segregated-ice prototype, not a discrete lens solver.
SP-inspired local conversion in a prescribed temperature band; water comes only
from matrix storage/transport. Ice volume opens a separate subcell compartment.
Transport and local phase transfer are split, with independent trial histories.
"""
from dataclasses import dataclass
from copy import copy
import numpy as np
from .mechanical1d import MechanicalColumn
from .irreversible1d import HistoryMaterial,HistoryColumn
from .hydrothermal1d import RHO
from .thermal import RHO_I

@dataclass(frozen=True)
class SegregationLaw:
    sp:float=2e-10 # m2/(s K), hypothetical
    stress_scale_pa:float=100000.
    cold:float=-1.0
    warm:float=-.02
    melt_rate:float=.02 # 1/(s K)
    def __post_init__(self):
        if not np.isfinite(list(vars(self).values())).all() or self.sp<0 or self.stress_scale_pa<=0 or not self.cold<self.warm<0 or self.melt_rate<0:raise ValueError('invalid segregation law')
    def effective_sp(self,load):return self.sp*np.exp(-load/self.stress_scale_pa)
    def growth_rate(self,t,gradient,J,load):
        # Unit-integral beta(2,2) weight in temperature space. In a resolved
        # monotone linear fringe integral of rate dX = SP_eff * gradient.
        x=(np.asarray(t)-self.cold)/(self.warm-self.cold)
        weight=6*np.clip(x,0,1)*(1-np.clip(x,0,1))/(self.warm-self.cold)
        return self.effective_sp(load)*np.maximum(gradient,0)**2*weight*J

class SegregationMaterial(HistoryMaterial):
    def __init__(self,soil,law,h0,collapse,segregation):
        super().__init__(soil,law,h0,collapse);self.segregation=segregation
        self.lens=np.zeros_like(h0);self.grown=np.zeros_like(h0);self.lens_melted=np.zeros_like(h0)
    def state(self,h,t,h0=None):
        a=super().state(h,t,h0);a['pore_I']=a['I'].copy();a['matrix_J']=a['J'].copy();a['matrix_W']=a['W'].copy()
        S=np.zeros_like(a['W']) if h0 is not None else self.lens
        V=RHO/RHO_I*S;J=a['J']+V
        if np.any(abs(J-1)>.15):raise ValueError('combined strain outside prototype domain')
        # Matrix porosity excludes segregated ice; bulk fractions include it.
        a['matrix_n']=a['n'].copy();f=a['f']*a['J'][...,None];f[...,2]+=V;f/=J[...,None]
        a['f']=f;a['n']=1-f[...,0];a['W']=a['W']+S;a['I']=a['I']+S
        a['H']=a['H']+RHO*self.base.ice_c*S*np.asarray(t)
        a['C']=(a['C']*a['J']+RHO*self.base.ice_c*S)/J
        a['k']=J/(a['J']/a['k']+V/2.2)
        # Distributed ice compartment, NOT impermeable discrete lens.
        a['K']=a['K']*(a['J']/J)**2
        a['J']=J;a['e']=J-1;a['lens']=S.copy();return a
    def initialize(self,h,t):
        super().initialize(h,t);self.previous_ice=self.state(h,t)['pore_I'].copy();self.peak_ice=self.previous_ice.copy()
    def committed(self,h,t):
        a=self.state(h,t);new=copy(self);new.previous_ice=a['pore_I'].copy();new.peak_ice=np.maximum(self.peak_ice,a['pore_I']);new.melted=self.melted+np.maximum(self.previous_ice-a['pore_I'],0);new.permanent=a['plastic'].copy();return new

class SegregationColumn(HistoryColumn):
    def __init__(self,length,cells,soil,law,reference_head,collapse,segregation=SegregationLaw(),gravity=False,advection=True):
        super().__init__(length,cells,soil,law,reference_head,collapse,gravity,advection)
        self.soil=SegregationMaterial(soil,law,self.soil.h0,collapse,segregation)
    def growth_increment(self,a,t,z,edges,tt,grad,dt):
        return self.soil.segregation.growth_rate(t,grad,a['J'],self.soil.law.load_pa)*dt
    def prepare_transfer(self,new,mat,growth,melt):
        pass
    def local_transfer(self,h,t,dt,top,bottom):
        mat=self.soil;a=mat.state(h,t);z,edges=self.geometry(a);sg=mat.segregation
        tt=np.r_[t[0] if top.temperature is None else top.temperature,t,t[-1] if bottom.temperature is None else bottom.temperature]
        grad=np.gradient(tt,np.r_[0,z,edges[-1]])[1:-1]
        growth=self.growth_increment(a,t,z,edges,tt,grad,dt)
        # Only local mobile liquid is directly available; matrix transport
        # supplies subsequent steps. No external source is added here.
        growth=np.minimum(growth,.25*np.maximum(a['L']-mat.base.residual,0))
        melt=mat.lens*(-np.expm1(-sg.melt_rate*np.maximum(t,0)*dt))
        delta=growth-melt
        if not np.any(delta):return h,t,mat,0.,0.
        new=copy(mat);new.lens=mat.lens+delta
        self.prepare_transfer(new,mat,growth,melt)
        target=np.column_stack((a['W']/.1,a['H']/mat.capacity))
        x=np.column_stack((np.arcsinh(h),t));active=np.flatnonzero(delta!=0)
        def res(x):
            d=new.state(np.sinh(x[:,0]),x[:,1]);return np.column_stack((d['W']/.1,d['H']/mat.capacity))-target
        for it in range(30):
            r=res(x)
            if np.max(abs(r))<2e-11:break
            jac=np.empty((len(active),2,2));eps=1e-6
            for j in range(2):
                xp=x.copy();xm=x.copy();xp[active,j]+=eps;xm[active,j]-=eps
                jac[:,:,j]=(res(xp)[active]-res(xm)[active])/(2*eps)
            try:p=np.linalg.solve(jac,-r[active,:,None])[...,0]
            except np.linalg.LinAlgError as exc:raise RuntimeError('local transfer Jacobian') from exc
            merit=np.linalg.norm(r[active])
            for k in range(24):
                y=x.copy();y[active]+=p*2.**(-k)
                if np.any(y[:,0]>=0):continue
                try:rr=res(y)
                except ValueError:continue
                if np.linalg.norm(rr[active])<merit:x=y;break
            else:raise RuntimeError('local transfer line search')
        else:raise RuntimeError('local transfer iteration limit')
        # No growth through warming past 0 C or melting through cooling below 0.
        if np.any((growth>0)&(x[:,1]>1e-8)) or np.any((melt>0)&(x[:,1]<-1e-8)):raise RuntimeError('phase transfer crossed melting point; reduce dt')
        new.grown=mat.grown+growth;new.lens_melted=mat.lens_melted+melt
        rr=res(x);return np.sinh(x[:,0]),x[:,1],new,float(abs(rr[:,0]).max()*.1),float(abs(rr[:,1]).max()*mat.capacity)
    def step(self,h,t,dt,top,bottom,**kwargs):
        if self.soil.previous_ice is None:raise ValueError('initialize history first')
        old=self.soil.state(h,t);hh,tt,b=MechanicalColumn.step(self,h,t,dt,top,bottom,**kwargs)
        hh,tt,mat,wr,er=self.local_transfer(hh,tt,dt,top,bottom);a=mat.state(hh,tt)
        b.update(water_change_m=float((a['W']-old['W']).sum()*self.dz),energy_change_J_m2=float((a['H']-old['H']).sum()*self.dz),transfer_water_error=wr,transfer_energy_error=er)
        self.soil=mat.committed(hh,tt);return hh,tt,b

from .mechanical_adaptive import MechanicalControl
from .adaptive1d import bounded_step,front_depth

def integrate(c,h,t,end,b,ctl=MechanicalControl(),checkpoints=()):
    if not np.isfinite(end) or end<=0:raise ValueError('invalid duration')
    time=0.;dt=min(30.,ctl.max_dt);trace=[];profiles=[];bud=[];status='ok';message=''
    for stop in sorted(set([float(end)]+[float(x) for x in checkpoints if 0<x<end])):
        while stop-time>1e-9:
            step=min(dt,stop-time);row=dict(time_start_s=time,dt_s=step,accepted=False,reason='',error_ratio=np.nan)
            try:
                full=c.fork();half=c.fork();hf,tf,_,_=bounded_step(full,h,t,step,b,ctl);h1,t1,d1,_=bounded_step(half,h,t,step/2,b,ctl);h2,t2,d2,_=bounded_step(half,h1,t1,step/2,b,ctl)
                a=full.soil.state(hf,tf);d=half.soil.state(h2,t2);z1,e1=full.geometry(a);z2,e2=half.geometry(d)
                f1=front_depth(z1,tf,e1[-1],b[0].temperature,b[1].temperature);f2=front_depth(z2,t2,e2[-1],b[0].temperature,b[1].temperature)
                err=dict(water=float(abs(a['W']-d['W']).max()),ice=float(abs(a['I']-d['I']).max()),temperature=float(abs(tf-t2).max()),strain=float(abs(a['e']-d['e']).max()),plastic=float(abs(full.soil.permanent-half.soil.permanent).max()),melted=float(abs(full.soil.melted-half.soil.melted).max()),lens=float(abs(full.soil.lens-half.soil.lens).max()),lens_grown=float(abs(full.soil.grown-half.soil.grown).max()),lens_melted=float(abs(full.soil.lens_melted-half.soil.lens_melted).max()),front=float(abs(f1-f2)) if np.isfinite(f1+f2) else np.nan)
                ratio=max(v/getattr(ctl,{'plastic':'strain','melted':'ice','lens':'ice','lens_grown':'ice','lens_melted':'ice'}.get(k,k)) for k,v in err.items() if np.isfinite(v));row.update(error_ratio=ratio,**{'error_'+k:v for k,v in err.items()})
                if ratio<=1:
                    c.soil=half.soil;h,t=h2,t2;time+=step;bud.extend([d1,d2]);row.update(accepted=True,reason='accepted',time_end_s=time);dt=min(ctl.max_dt,max(ctl.min_dt,step*min(2.,max(.5,.9/max(ratio,1e-12)**.5))))
                else:row['reason']='time_error';dt=step*max(.2,min(.8,.9/ratio**.5))
            except (RuntimeError,ValueError) as exc:row.update(reason='nonlinear_failure',message=str(exc));dt=step/2
            trace.append(row)
            if not row['accepted']:
                if step<=ctl.min_dt*(1+1e-10):status='failed';message=row.get('message',row['reason']);break
                dt=max(ctl.min_dt,dt)
        if status!='ok':break
        profiles.append((time,h.copy(),t.copy(),c.soil))
    return dict(status=status,message=message,elapsed_s=time),profiles,trace,bud
