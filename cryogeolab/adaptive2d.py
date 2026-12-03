"""Step doubling for backward Euler. Only accepted half-steps enter the ledger."""
from dataclasses import dataclass
import numpy as np

@dataclass(frozen=True)
class ErrorControl:
    head: float=.002
    temperature: float=.002
    water: float=2e-5
    ice: float=2e-5
    relative: float=.002
    def __post_init__(self):
        if not np.isfinite([self.head,self.temperature,self.water,self.ice,self.relative]).all() or min(self.head,self.temperature,self.water,self.ice)<=0 or self.relative<0:raise ValueError('invalid tolerances')
    def ratios(self,soil,full,half):
        a,b=full;c,d=half
        w,_,i,*_=soil.pressure_state(a,b);v,_,j,*_=soil.pressure_state(c,d)
        return {k:float(np.max(np.abs(x-y)/(at+self.relative*np.maximum(np.abs(x),np.abs(y))))) for k,x,y,at in [('head',a,c,self.head),('temperature',b,d,self.temperature),('water',w,v,self.water),('ice',i,j,self.ice)]}

def integrate(s,h,t,start,end,forcing,dt=60.,min_dt=.05,max_dt=300.,control=ErrorControl(),on_accept=None,events=()):
    """forcing(time) -> keyword args for step. on_accept(time, dt, old_h,old_t,new_h,new_t,ledger,kwargs). Events are mandatory interval endpoints."""
    if not np.isfinite([start,end,dt,min_dt,max_dt]).all() or not start<end or not 0<min_dt<=dt<=max_dt:raise ValueError('invalid time controls')
    h,t=np.array(h,float,copy=True),np.array(t,float,copy=True);time=float(start);trace=[]
    stops=sorted(set(float(v) for v in events if start<v<end)|{float(end)})
    for stop in stops:
        while time<stop-1e-10:
            d=min(dt,stop-time);mid=time+d/2;finish=time+d;reason='';ratios={k:np.nan for k in ('head','temperature','water','ice')}
            try:
                k1=forcing(mid);k2=forcing(finish)
                a,b,_=s.step(h,t,d,**k2);c,e,l1=s.step(h,t,d/2,**k1);f,g,l2=s.step(c,e,d/2,**k2)
                ratios=control.ratios(s.soil,(a,b),(f,g));r=max(ratios.values());reason='' if r<=1 else 'time_error'
            except RuntimeError as exc:
                r=np.inf;reason='nonlinear';detail=str(exc)
            else:detail=''
            accepted=not reason;trace.append(dict(start_s=time,dt_s=d,accepted=accepted,reason=reason,detail=detail,ratio=r,**ratios))
            if accepted:
                if on_accept:
                    on_accept(mid,d/2,h,t,c,e,l1,k1);on_accept(finish,d/2,c,e,f,g,l2,k2)
                h,t=f,g;time=finish
                dt=min(max_dt,max(min_dt,d*min(2.,max(.5,.9/max(r,1e-12)**.5))))
            else:
                if d<=min_dt*(1+1e-12):raise RuntimeError(f'adaptive limit at {time}: {reason} {r}')
                dt=max(min_dt,d*(.5 if not np.isfinite(r) else min(.5,max(.1,.9/r**.5))))
    return h,t,trace
