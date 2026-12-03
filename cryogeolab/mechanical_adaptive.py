"""Reuse v085 controller with optional error hook; keeps historical behaviour unchanged."""
from dataclasses import dataclass
import numpy as np
from .adaptive1d import ErrorControl, front_depth, bounded_step

@dataclass(frozen=True)
class MechanicalControl(ErrorControl):
    strain:float=2.5e-4
    def __post_init__(self):super().__post_init__()

def compare(c,h1,t1,h2,t2,b,ctl):
    a=c.soil.state(h1,t1);d=c.soil.state(h2,t2);z1,e1=c.geometry(a);z2,e2=c.geometry(d)
    f1=front_depth(z1,t1,e1[-1],b[0].temperature,b[1].temperature);f2=front_depth(z2,t2,e2[-1],b[0].temperature,b[1].temperature)
    err=dict(water=float(abs(a['W']-d['W']).max()),ice=float(abs(a['I']-d['I']).max()),temperature=float(abs(t1-t2).max()),strain=float(abs(a['e']-d['e']).max()),front=float(abs(f1-f2)) if np.isfinite(f1+f2) else np.nan)
    return max(v/getattr(ctl,k) for k,v in err.items() if np.isfinite(v)),err

def integrate(c,h,t,end,b,ctl=MechanicalControl(),checkpoints=()):
    time=0.;dt=min(30.,ctl.max_dt);trace=[];profiles=[];budgets=[];status='ok';message=''
    for stop in sorted(set([float(end)]+[float(x) for x in checkpoints if 0<x<end])):
        while stop-time>1e-9:
            step=min(dt,stop-time);row=dict(time_start_s=time,dt_s=step,accepted=False,reason='',error_ratio=np.nan)
            try:
                a,u,_,_=bounded_step(c,h,t,step,b,ctl);a1,u1,d1,_=bounded_step(c,h,t,step/2,b,ctl);a2,u2,d2,_=bounded_step(c,a1,u1,step/2,b,ctl)
                ratio,e=compare(c,a,u,a2,u2,b,ctl);row.update(error_ratio=ratio,**{'error_'+k:v for k,v in e.items()})
                if ratio<=1:
                    h,t=a2,u2;time+=step;budgets.extend([d1,d2]);row.update(accepted=True,reason='accepted',time_end_s=time);dt=min(ctl.max_dt,max(ctl.min_dt,step*min(2.,max(.5,.9/max(ratio,1e-12)**.5))))
                else:row['reason']='time_error';dt=step*max(.2,min(.8,.9/ratio**.5))
            except RuntimeError as exc:row.update(reason='nonlinear_failure',message=str(exc));dt=step/2
            trace.append(row)
            if not row['accepted']:
                if step<=ctl.min_dt*(1+1e-10):status='failed';message=row.get('message',row['reason']);break
                dt=max(ctl.min_dt,dt)
        if status!='ok':break
        profiles.append((time,h.copy(),t.copy()))
    return dict(status=status,message=message,elapsed_s=time),profiles,trace,budgets
