"""Small-strain staggered THM research prototype, reference-volume FV/Q4.
Phenomenological distributed segregated ice, not explicit ice lenses.
No pressure work, mechanical dissipation heat, or physical gas-volume closure.
"""
from dataclasses import dataclass
import numpy as np
from .hydrothermal2d import Hydrothermal2D
from .mechanical2d import Elastic2D
from .hydrothermal1d import RHO, LF, G
from .heat2d import SIDES,field

ICE_RATIO=1000/920
@dataclass(frozen=True)
class THMParameters:
    biot: float=.6
    growth: float=1e-5 # s^-1, illustrative water-equivalent volume rate
    melt: float=.004 # s^-1 K^-1
    lens_max: float=.012
    collapse_fraction: float=.65
    feedback: bool=True
    mobility_exponent: float=3.
    def __post_init__(self):
        a=[self.biot,self.growth,self.melt,self.lens_max,self.collapse_fraction,self.mobility_exponent]
        if not np.isfinite(a).all() or min(a)<0 or self.biot>1 or self.collapse_fraction>1 or self.lens_max>=.1:raise ValueError('invalid THM parameters')

@dataclass
class State:
    h:np.ndarray; T:np.ndarray; lens:np.ndarray; collapse:np.ndarray; ev:np.ndarray

class FeedbackFV(Hydrothermal2D):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.scale=np.ones(self.grid.shape);self.lens=np.zeros(self.grid.shape)
    def rates(self,h,t,bc):
        qx,qz,fx,fz,qb,fb,w,l,i,H=super().rates(h,t,bc)
        return qx,qz,fx,fz,qb,fb,self.scale*w+self.lens,self.scale*l,self.scale*i,self.soil.capacity*t+RHO*LF*self.scale*l

class THM2D:
    def __init__(self,grid,soil,E,nu=.3,params=THMParameters(),**kwargs):
        self.g,self.soil,self.p=grid,soil,params
        self.fv=FeedbackFV(grid,soil,**kwargs);self.mech=Elastic2D(grid,E,nu)
        self.mx=self.fv.mx.copy();self.mz=self.fv.mz.copy();self.porosity=soil.saturated
        self.href=None
    def initialize(self,h,T):
        h=field(h,self.g.shape,'head');T=field(T,self.g.shape,'temperature');self.href=h.copy();zero=np.zeros_like(h)
        return State(h,T,zero.copy(),zero.copy(),zero.copy())
    def scale(self,ev,lens):
        # pore capacity per reference volume, segregated ice occupies additional volume
        s=1+(self.p.biot*ev-ICE_RATIO*lens)/self.porosity if self.p.feedback else np.ones_like(ev)
        if np.any((s<.5)|(s>1.5)) or not np.isfinite(s).all():raise RuntimeError('outside small-strain pore capacity range')
        return s
    def storage(self,s):
        w,l,i,*_=self.soil.pressure_state(s.h,s.T);a=self.scale(s.ev,s.lens)
        return a*w+s.lens,a*l,a*i,self.soil.capacity*s.T+RHO*LF*a*l
    def elastic(self,s,traction=(0.,0.)):
        w,l,i,H=self.storage(s);chi=np.clip(l/(self.porosity*self.scale(s.ev,s.lens)),0,1)
        # Equivalent unfrozen head, not a measured liquid or ice pressure.
        pore=self.p.biot*chi*RHO*G*(s.h-self.href)
        free=((ICE_RATIO-1)*i+ICE_RATIO*s.lens-s.collapse)/3
        r=self.mech.solve(free+pore/self.mech.bulk3.reshape(self.g.shape),top_traction=traction)
        r['effective_stress']=r['stress'].copy();r['effective_stress'][...,:2]+=pore[...,None]
        r['pore_term_Pa']=pore;r['free_eigenstrain']=free
        return r
    def kinetics(self,old,h,T,ev,lens,dt):
        _,l,*_=self.soil.pressure_state(h,T)
        # Smooth cold-side window: zero at thaw and far below freezing.
        cold=np.maximum(-T,0);gate=(cold/.2)*np.exp(1-cold/.2)
        rate=self.p.growth*gate*np.clip(l/self.porosity,0,1)
        # analytic backward Euler for bounded growth/melt; fixed old state in each iterate
        if self.p.lens_max>0:
            I=(old.lens+dt*rate)/(1+dt*(rate/self.p.lens_max+self.p.melt*np.maximum(T,0)))
        else:I=np.zeros_like(l)
        C=old.collapse+self.p.collapse_fraction*ICE_RATIO*np.maximum(old.lens-I,0)
        return I,C
    def step(self,old,dt,water=None,heat=None,traction=(0.,0.),max_outer=60,tol=2e-9):
        if self.href is None:raise ValueError('initialize first')
        w0,_,_,H0=self.storage(old);ev=old.ev.copy();I=old.lens.copy();C=old.collapse.copy();inner=0
        for outer in range(1,max_outer+1):
            self.fv.scale=self.scale(ev,I);self.fv.lens=I
            self.fv.mx=self.mx*self.fv.scale**self.p.mobility_exponent;self.fv.mz=self.mz*self.fv.scale**self.p.mobility_exponent
            h,T,d=self.fv.step(old.h,old.T,dt,water,heat,old_storage=(w0,H0));inner+=d['iterations']
            trial=State(h,T,I,C,ev);r=self.elastic(trial,traction)
            en=r['strain'][...,0]+r['strain'][...,1];In,Cn=self.kinetics(old,h,T,ev,I,dt)
            err=max(np.max(abs(en-ev)),np.max(abs(In-I)),np.max(abs(Cn-C)))
            if err<=tol:
                # audit actual accepted storage and constitutive residual; do not overwrite iterates
                w,_,_,H=self.storage(trial);V=self.g.volume
                dw=float((w-w0).sum()*V);dH=float((H-H0).sum()*V)
                d.update(outer=outer,inner_total=inner,coupling_residual=float(err),water_change=dw,energy_change=dH,water_residual=dw-sum(d['water_'+s] for s in SIDES),heat_residual=dH-sum(d['heat_'+s] for s in SIDES),force_residual=r['free_residual'])
                return trial,r,d
            relax=.7
            ev=ev+relax*(en-ev);I=I+relax*(In-I);C=C+relax*(Cn-C)
        raise RuntimeError(f'THM outer iteration failed: {err:.3g}')
