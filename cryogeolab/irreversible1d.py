"""Implicit net-ice-loss collapse prototype. D002 constrains load slope only."""
from dataclasses import dataclass
from copy import copy
import numpy as np
from .mechanical1d import MechanicalColumn, MaterialState
from .mechanical_adaptive import MechanicalControl
from .adaptive1d import bounded_step,front_depth

@dataclass(frozen=True)
class CollapseLaw:
    slope_pct:float
    pressure_kpa:float
    ice_scale:float=.2
    enabled:bool=True
    def __post_init__(self):
        if not np.isfinite([self.slope_pct,self.pressure_kpa,self.ice_scale]).all() or self.slope_pct<0 or not 25<=self.pressure_kpa<=100 or self.ice_scale<=0 or self.coefficient>=1:raise ValueError('collapse parameters outside supported prototype')
    @property
    def coefficient(self):return self.slope_pct/100*np.log(self.pressure_kpa/25)/self.ice_scale if self.enabled else 0.

class HistoryMaterial(MaterialState):
    def __init__(self,soil,law,h0,collapse):
        super().__init__(soil,law,h0);self.collapse=collapse;self.previous_ice=None
    def strain_response(self,ds,mech,a,boundary):
        if boundary or self.previous_ice is None or self.law.rigid:return super().strain_response(ds,mech,a,boundary)
        B=self.base.saturated-self.base.residual;c=self.collapse.coefficient
        e0=(mech-self.permanent+a*B)/(1-a)
        active=(B+e0)*ds<self.previous_ice
        den=1-a-c*ds
        if np.any(den<=0):raise ValueError('collapse feedback singular')
        e1=(mech-self.permanent-c*self.previous_ice+(a+c*ds)*B)/den
        e=np.where(active,e1,e0)
        return e,self.permanent+c*np.maximum(self.previous_ice-(B+e)*ds,0)
    def initialize(self,h,t):
        if self.previous_ice is not None:raise ValueError('history already initialized')
        a=self.state(h,t);self.previous_ice=a['I'].copy();self.peak_ice=a['I'].copy();self.melted=np.zeros_like(h);self.permanent=np.zeros_like(h)
    def committed(self,h,t):
        a=self.state(h,t);new=copy(self);new.previous_ice=a['I'].copy();new.peak_ice=np.maximum(self.peak_ice,a['I']);new.melted=self.melted+np.maximum(self.previous_ice-a['I'],0);new.permanent=a['plastic'].copy();return new

class HistoryColumn(MechanicalColumn):
    def __init__(self,length,cells,soil,law,reference_head,collapse,gravity=True,advection=True):
        super().__init__(length,cells,soil,law,reference_head,gravity,advection);self.soil=HistoryMaterial(soil,law,self.soil.h0,collapse)
        if abs(law.load_pa/1000-collapse.pressure_kpa)>1e-10 or law.rigid:raise ValueError('constant load must match collapse law; deformable only')
    def fork(self):
        c=copy(self);c.soil=copy(self.soil);return c
    def step(self,h,t,dt,top,bottom,**kwargs):
        if self.soil.previous_ice is None:raise ValueError('initialize history first')
        hh,tt,b=super().step(h,t,dt,top,bottom,**kwargs);self.soil=self.soil.committed(hh,tt);return hh,tt,b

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
                err=dict(water=float(abs(a['W']-d['W']).max()),ice=float(abs(a['I']-d['I']).max()),temperature=float(abs(tf-t2).max()),strain=float(abs(a['e']-d['e']).max()),plastic=float(abs(full.soil.permanent-half.soil.permanent).max()),melted=float(abs(full.soil.melted-half.soil.melted).max()),front=float(abs(f1-f2)) if np.isfinite(f1+f2) else np.nan)
                ratio=max(v/getattr(ctl,{'plastic':'strain','melted':'ice'}.get(k,k)) for k,v in err.items() if np.isfinite(v));row.update(error_ratio=ratio,**{'error_'+k:v for k,v in err.items()})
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
