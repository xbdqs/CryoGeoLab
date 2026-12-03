"""Conservative backward Euler step doubling; retain two-half-step state."""
from dataclasses import dataclass
import re
import numpy as np

@dataclass(frozen=True)
class ErrorControl:
    water:float=.001
    ice:float=.001
    temperature:float=.02
    front:float=.001
    min_dt:float=.01
    max_dt:float=450.
    newton_tol:float=1e-8
    residual_cap:float=1e-8
    def __post_init__(self):
        v=list(vars(self).values())
        if not np.isfinite(v).all() or min(v)<=0 or self.min_dt>self.max_dt or self.residual_cap<self.newton_tol:raise ValueError('invalid error control')

def front_depth(z,t,length,top=None,bottom=None):
    """Top-down freezing front, NaN if multiple fronts or reversed geometry."""
    z=np.r_[0,z,length];t=np.r_[t[0] if top is None else top,t,t[-1] if bottom is None else bottom]
    if np.all(t>=0):return 0.
    if np.all(t<=0):return length
    if t[0]>0:return np.nan
    j=np.flatnonzero((t[:-1]<=0)&(t[1:]>0))
    if len(j)!=1 or np.any(t[j[0]+1:]<0):return np.nan
    j=j[0];return float(z[j]-t[j]*(z[j+1]-z[j])/(t[j+1]-t[j]))

def errors(c,h1,t1,h2,t2,b,ctl):
    w1,_,i1,*_=c.soil.pressure_state(h1,t1);w2,_,i2,*_=c.soil.pressure_state(h2,t2)
    f1=front_depth(c.z,t1,c.n*c.dz,b[0].temperature,b[1].temperature);f2=front_depth(c.z,t2,c.n*c.dz,b[0].temperature,b[1].temperature)
    e=dict(water=float(abs(w1-w2).max()),ice=float(abs(i1-i2).max()),temperature=float(abs(t1-t2).max()),front=float(abs(f1-f2)) if np.isfinite(f1+f2) else np.nan)
    return max(v/getattr(ctl,k) for k,v in e.items() if np.isfinite(v)),e

def bounded_step(c,h,t,dt,b,ctl):
    try:return (*c.step(h,t,dt,*b,tol=ctl.newton_tol),False)
    except RuntimeError as exc:
        m=re.search(r'line search failed; residual=([\d.eE+-]+)',str(exc))
        if not m or ctl.residual_cap<=ctl.newton_tol or float(m[1])>=ctl.residual_cap:raise
        return (*c.step(h,t,dt,*b,tol=ctl.residual_cap),True)

def integrate(c,h,t,end,boundary_at,ctl=ErrorControl(),initial_dt=30.,checkpoints=()):
    if not np.isfinite(end) or end<=0 or not np.isfinite(initial_dt) or initial_dt<=0:raise ValueError('time')
    stops=sorted(set([float(end)]+[float(x) for x in checkpoints if 0<x<end]));time=0.;dt=min(initial_dt,ctl.max_dt);trace=[];profiles=[];budgets=[];status='ok';message=''
    for stop in stops:
        while stop-time>1e-9:
            step=min(dt,stop-time);row=dict(time_start_s=time,dt_s=step,accepted=False,reason='',error_ratio=np.nan,retries=0)
            try:
                b=boundary_at(time+step);mid=boundary_at(time+step/2)
                a,u,_,r0=bounded_step(c,h,t,step,b,ctl)
                a1,u1,d1,r1=bounded_step(c,h,t,step/2,mid,ctl)
                a2,u2,d2,r2=bounded_step(c,a1,u1,step/2,b,ctl)
                row['retries']=int(r0)+int(r1)+int(r2);ratio,e=errors(c,a,u,a2,u2,b,ctl);row.update(error_ratio=ratio,**{'error_'+k:v for k,v in e.items()})
                if ratio<=1:
                    h,t=a2,u2;time+=step;budgets.extend([d1,d2]);row.update(accepted=True,reason='accepted',time_end_s=time,max_residual=max(d1['max_residual'],d2['max_residual']));dt=min(ctl.max_dt,max(ctl.min_dt,step*min(2.,max(.5,.9/max(ratio,1e-12)**.5))))
                else:row['reason']='time_error';dt=step*max(.2,min(.8,.9/ratio**.5))
            except RuntimeError as exc:row.update(reason='nonlinear_failure',message=str(exc));dt=step/2
            trace.append(row)
            if not row['accepted']:
                if step<=ctl.min_dt*(1+1e-10):status='failed';message=f"minimum trial step reached: {row['reason']}";break
                dt=max(ctl.min_dt,dt)
        if status!='ok':break
        profiles.append((time,h.copy(),t.copy()))
    return dict(status=status,message=message,elapsed_s=time),profiles,trace,budgets
