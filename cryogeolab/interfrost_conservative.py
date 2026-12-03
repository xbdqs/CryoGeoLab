"""Reference-invariant conservative candidate, not the original INTERFROST PDE.
Effective linear storage treated as liquid mass; constant reference-density flux.
No pressure work, full EOS, deformation, or mechanical energy.
"""
import numpy as np
from scipy.sparse.linalg import spsolve
from .interfrost2d import InterFrost2D,N,RHO,RI,CW,CI,RS,CS,G,BETA,L,saturation,capacity,enthalpy

class ConservativeInterFrost2D(InterFrost2D):
    def __init__(self,case,gradient,nx,nz,offset=0.):
        super().__init__(case,gradient,nx,nz,datum=0.)
        self.offset=float(offset) # common specific energy shift J/kg, not a temperature
    def masses(self,h,t):
        s=saturation(t)
        return N*RHO*s*(1+RHO*G*BETA*h),N*RI*(1-s)
    def storage(self,h,t):
        w,i=self.masses(h,t)
        # ice reference enthalpy at 0 C = 0, water at 0 C = L
        return w+i, (1-N)*RS*CS*t+w*(CW*t+L)+i*CI*t+self.offset*(w+i)
    def flux(self,h,t):
        qx,qy,fx,fy,qb,fb=super().flux(h,t)
        c=RHO*(L+self.offset)
        return qx,qy,fx+c*qx,fy+c*qy,qb,{k:fb[k]+c*v for k,v in qb.items()}
    def step(self,h,t,dt,tol=2e-9,maxiter=50):
        g=self.grid; offset=self.offset; self.offset=0.; m0,e0=self.storage(h,t);fac=dt/g.volume
        # Row operation subtracts offset times mass equation. This is NOT a change of PDE.
        def unpack(x):return x[::2].reshape(g.shape),x[1::2].reshape(g.shape)
        def residual(x):
            a,b=unpack(x);m,e=self.storage(a,b);qx,qy,fx,fy,qb,fb=self.flux(a,b)
            rm=m-m0-fac*RHO*self.net(qx,qy,qb)
            re=e-e0-fac*self.net(fx,fy,fb)-self.offset*rm
            return np.column_stack((rm.ravel()/30,re.ravel()/1e7)).ravel()
        # Evaluate invariant residual directly at zero shift to avoid cancellation in FD Jacobian.
        try:
            x=np.column_stack((h.ravel(),t.ravel())).ravel();r=residual(x)
            for it in range(maxiter+1):
                norm=np.max(abs(r))
                if norm<tol:break
                if it==maxiter:raise RuntimeError(f'iteration limit residual {norm:g}')
                d=spsolve(self.jacobian(residual,x),-r);merit=np.linalg.norm(r)
                for j in range(24):
                    y=x+d*2.**(-j);rr=residual(y)
                    if np.isfinite(rr).all() and np.linalg.norm(rr)<merit*(1-1e-4*2.**(-j)):
                        x,r=y,rr;break
                else:raise RuntimeError(f'line search residual {norm:g}')
        finally:self.offset=offset
        a,b=unpack(x);m0,e0=self.storage(h,t);m,e=self.storage(a,b);qx,qy,fx,fy,qb,fb=self.flux(a,b)
        dw=(m-m0).sum()*g.volume/RHO;de=(e-e0).sum()*g.volume
        wi=dt*sum(v.sum() for v in qb.values());ei=dt*sum(v.sum() for v in fb.values())
        return a.copy(),b.copy(),dict(dt_s=dt,iterations=it,max_residual=float(norm),water_increment_m3=float(dw),water_in_m3=float(wi),water_residual_m3=float(dw-wi),heat_increment_J=float(de),heat_in_J=float(ei),heat_residual_J=float(de-ei))
    def metrics(self,h,t):
        # PM2 uses original protocol Kelvin sensible flux convention, not the new total enthalpy flux.
        p=InterFrost2D(self.case,self.gradient,self.grid.nx,self.grid.nz,datum=273.15)
        d=p.metrics(h,t)
        _,_,_,_,_,fb=self.flux(h,t)
        d['conservative_heat_out_W']=float(-sum(v.sum() for v in fb.values()))
        return d
