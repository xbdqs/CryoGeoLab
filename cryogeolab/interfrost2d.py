"""InterFrost TH2/TH3 saturated fixed-geometry protocol adapter.
Pressure equation uses protocol's incremental compressibility, not an exact EOS.
Heat primitive integrates apparent heat capacity; advective datum 0 K.
Coordinates x,y horizontal (or total head), unit out-of-plane thickness.
"""
import numpy as np
from scipy.special import erf
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import spsolve
from .heat2d import Grid2D
from .hydrothermal2d import Hydrothermal2D, harmonic
N=.37; RHO=1000.; RI=920.; CW=4182.; CI=2060.; CS=835.; RS=2650.; G=9.81; BETA=1e-8; L=334000.; SR=.05; W=.5
K0=1.3e-10*RHO*G/1.793e-3
COLD=N*RI*CI+(1-N)*RS*CS; DC=N*(RHO*CW-RI*CI)

def saturation(t):
    return SR+(1-SR)*np.exp(-(np.minimum(t,0.)/W)**2)
def permeability(t):
    return K0*np.maximum(10**(-50*N*(1-saturation(t))),1e-6)
def conductivity(t): return (1-N)*9+N*(2.14+(0.6-2.14)*saturation(t))
def capacity(t): return COLD+DC*saturation(t)
def enthalpy(t):
    t=np.asarray(t); s=saturation(t)
    sint=np.where(t>=0,t,SR*t+(1-SR)*W*np.sqrt(np.pi)/2*erf(t/W))
    return COLD*t+DC*sint+N*RI*L*(s-1)

class InterFrost2D(Hydrothermal2D):
    def __init__(self,case,gradient,nx,nz,datum=273.15):
        if case not in ('TH2','TH3') or gradient<0: raise ValueError('invalid case or gradient')
        super().__init__(Grid2D(3. if case=='TH2' else 1.,1.,nx,nz),gravity=False)
        self.case=case;self.gradient=gradient;self.left=gradient*self.grid.width;self.datum=datum
    def initial_temperature(self):
        x,y=self.grid.mesh
        if self.case=='TH2': frozen=(abs(x-1)<=.333/2)&(abs(y-.5)<=.333/2)
        else: frozen=((x-.5)**2+(y+.1)**2<=.5099**2)|((x-.5)**2+(y-1.1)**2<=.5099**2)
        # Circle centers must match the protocol's 0.0901 m half gap: centers at -0.1,+1.1.
        return np.where(frozen,-5.,5.)
    def steady(self,t):
        g=self.grid;k=permeability(t);ids=self.ids
        i=np.r_[ids[:,:-1].ravel(),ids[:-1,:].ravel()];j=np.r_[ids[:,1:].ravel(),ids[1:,:].ravel()]
        w=np.r_[harmonic(k[:,:-1],k[:,1:]).ravel()*g.dz/g.dx,harmonic(k[:-1,:],k[1:,:]).ravel()*g.dx/g.dz]
        A=coo_matrix((np.r_[w,w,-w,-w],(np.r_[i,j,i,j],np.r_[i,j,j,i])),shape=(ids.size,ids.size)).tocsr()
        dl=2*k[:,0]*g.dz/g.dx;dr=2*k[:,-1]*g.dz/g.dx; d=np.zeros(ids.size);b=d.copy();d[ids[:,0]]=dl;d[ids[:,-1]]=dr;b[ids[:,0]]=dl*self.left
        return spsolve(A+diags(d),b).reshape(g.shape)
    def flux(self,h,t):
        g=self.grid;k=permeability(t);kt=conductivity(t)
        qx=harmonic(k[:,:-1],k[:,1:])*(h[:,:-1]-h[:,1:])*g.dz/g.dx
        qy=harmonic(k[:-1,:],k[1:,:])*(h[:-1,:]-h[1:,:])*g.dx/g.dz
        fx=harmonic(kt[:,:-1],kt[:,1:])*(t[:,:-1]-t[:,1:])*g.dz/g.dx+RHO*CW*qx*(self.datum+np.where(qx>=0,t[:,:-1],t[:,1:]))
        fy=harmonic(kt[:-1,:],kt[1:,:])*(t[:-1,:]-t[1:,:])*g.dx/g.dz+RHO*CW*qy*(self.datum+np.where(qy>=0,t[:-1,:],t[1:,:]))
        qb=dict(left=2*k[:,0]*(self.left-h[:,0])*g.dz/g.dx,right=-2*k[:,-1]*h[:,-1]*g.dz/g.dx,bottom=np.zeros(g.nx),top=np.zeros(g.nx))
        fb=dict(left=2*kt[:,0]*(5-t[:,0])*g.dz/g.dx+RHO*CW*qb['left']*(self.datum+np.where(qb['left']>=0,5,t[:,0])),right=RHO*CW*qb['right']*(self.datum+t[:,-1]),bottom=np.zeros(g.nx),top=np.zeros(g.nx))
        if self.case=='TH3':
            fb['bottom']=2*kt[0,:]*(-5-t[0,:])*g.dx/g.dz;fb['top']=2*kt[-1,:]*(-5-t[-1,:])*g.dx/g.dz
        return qx,qy,fx,fy,qb,fb
    def step(self,h,t,dt,tol=2e-9,maxiter=35):
        g=self.grid; s0=saturation(t);e0=enthalpy(t); fac=dt/g.volume
        def unpack(x):return x[::2].reshape(g.shape),x[1::2].reshape(g.shape)
        def residual(x):
            a,b=unpack(x);s=saturation(b);qx,qy,fx,fy,qb,fb=self.flux(a,b)
            dw=N*s*RHO*G*BETA*(a-h)+N*(RHO-RI)/RHO*(s-s0)
            de=enthalpy(b)-e0
            return np.column_stack(((dw-fac*self.net(qx,qy,qb)).ravel()/.03,(de-fac*self.net(fx,fy,fb)).ravel()/1e7)).ravel()
        x=np.column_stack((h.ravel(),t.ravel())).ravel();r=residual(x)
        for i in range(maxiter+1):
            norm=np.max(abs(r))
            if norm<tol:
                a,b=unpack(x);s=saturation(b);qx,qy,fx,fy,qb,fb=self.flux(a,b)
                dw=(N*s*RHO*G*BETA*(a-h)+N*(RHO-RI)/RHO*(s-s0)).sum()*g.volume;de=(enthalpy(b)-e0).sum()*g.volume
                wi=dt*sum(v.sum() for v in qb.values());ei=dt*sum(v.sum() for v in fb.values())
                return a.copy(),b.copy(),dict(dt_s=dt,iterations=i,max_residual=float(norm),water_increment_m3=float(dw),water_in_m3=float(wi),water_residual_m3=float(dw-wi),heat_increment_J=float(de),heat_in_J=float(ei),heat_residual_J=float(de-ei))
            if i==maxiter:break
            J=self.jacobian(residual,x);d=spsolve(J,-r);merit=np.linalg.norm(r)
            for j in range(24):
                y=x+d*2.**(-j);rr=residual(y)
                if np.isfinite(rr).all() and np.linalg.norm(rr)<merit*(1-1e-4*2.**(-j)):
                    x,r=y,rr;break
            else:raise RuntimeError(f'line search residual {norm:g}')
        raise RuntimeError(f'iteration limit residual {norm:g}')
    def metrics(self,h,t):
        g=self.grid;s=saturation(t);_,_,_,_,qb,fb=self.flux(h,t);hs=self.steady(t);_,_,_,_,qs,_=self.flux(hs,t)
        # Steady flow diagnostic is independent of transient storage.
        keq=-qs['right'].sum()/self.gradient if self.gradient else np.nan
        def point(y):
            return float(np.interp(y,g.z,[np.interp(.5,g.x,row) for row in t]))
        return dict(Tmin_C=float(t.min()),liquid_m3=float((N*s).sum()*g.volume),net_heat_out_W=float(-sum(v.sum() for v in fb.values())),side_heat_out_W=float(-fb['top'].sum()-fb['bottom'].sum()),sensible_J=float((capacity(t)*(t+273.15)).sum()*g.volume),keq_m_s=float(keq),Pt1_C=point(.5),Pt2_C=point(.6802),outflow_m3_s=float(-qb['right'].sum()),head_min_m=float(h.min()),head_max_m=float(h.max()))
