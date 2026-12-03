"""Independent local stationary flow reference. Prescribed linear T; zero gravity
or monotonically increasing liquid head with negative flux under gravity.
The inverse-coordinate shooting method solves dz/dh_l=K/(gK-q), not an
assumed linear head profile. No coupling to heat in this local reference.
"""
import numpy as np
from scipy.integrate import solve_ivp, quad
from scipy.optimize import brentq
from .monotone1d import SmoothSoil


def conductivity(soil,p,t):
    # use common physical closure, independent of production quadrature
    return soil.pressure_state(np.asarray(p)-soil.suction(t),t)[4]


def isothermal_flux(soil,h0,h1,T,length):
    if length<=0:raise ValueError('length')
    lo,hi=sorted((h0,h1)); cuts=[v for v in (float(soil.suction(T)),0.) if lo<v<hi]
    a=quad(lambda x:float(conductivity(soil,x,T)),lo,hi,points=cuts,epsabs=1e-23,epsrel=1e-10,limit=300)[0]
    return np.sign(h0-h1)*a/length


def two_layer_flux(soil,p0,p1,t0,t1,length):
    """Exact two isothermal halves, zero gravity, common interface head."""
    if p0==p1:return 0.,p0
    def f(p):return isothermal_flux(soil,p0,p,t0,length/2)-isothermal_flux(soil,p,p1,t1,length/2)
    mid=brentq(f,min(p0,p1),max(p0,p1),xtol=1e-12)
    return isothermal_flux(soil,p0,mid,t0,length/2),mid


def local_flux(soil,p0,p1,t0,t1,length,gravity=0.,rtol=2e-8):
    """Inverse-coordinate solution for a linear prescribed temperature profile.
    Returns flux and interface head. Supports zero gravity for either direction,
    and upward-flow, increasing-head cases with p1-p0 > gravity*length.
    Other cases are rejected, not approximated. Signed log head coordinate.
    """
    if length<=0 or rtol<=0 or not np.isfinite([p0,p1,t0,t1,length,gravity]).all():raise ValueError('invalid local case')
    if gravity<0:raise ValueError('gravity')
    if abs(p1-p0-gravity*length)<1e-13:return 0.,(p0+p1)/2
    if gravity and not p1-p0>gravity*length:raise ValueError('gravity reference limited to upward flux')
    if soil.ks<=0:raise ValueError('positive conductivity required')
    a,b=np.sign([p0,p1])*np.log1p(np.abs([p0,p1])); delta=b-a
    if delta==0:raise ValueError('degenerate coordinate')
    direction=np.sign(delta); scale=soil.ks*abs(p1-p0)/length
    # integrate x=z/L versus normalized transformed head coordinate s
    def integrate(logratio,dense=False):
        mag=scale*np.exp(logratio); q=-direction*mag
        def rhs(s,x):
            u=a+delta*s;p=np.sign(u)*np.expm1(abs(u));T=t0+(t1-t0)*np.clip(x[0],0,1)
            k=float(conductivity(soil,p,T));den=gravity*k-q
            return [k*delta*np.exp(abs(u))/(length*den)]
        def stop(s,x):return x[0]-1.05
        stop.terminal=True;stop.direction=1
        sol=solve_ivp(rhs,(0,1),[0.],method='DOP853',rtol=rtol,atol=rtol*.02,max_step=.06,events=stop,dense_output=dense)
        if not sol.success:raise RuntimeError(sol.message)
        return sol,q
    # early stop prevents unnecessary integration when q is too small
    def residual(r):return integrate(r)[0].y[0,-1]-1
    hi=1.;lo=-8.
    while residual(lo)<0 and lo>-100:lo-=8
    if residual(lo)<0 or residual(hi)>0:raise RuntimeError('reference root not bracketed')
    root=brentq(residual,lo,hi,xtol=max(1e-10,rtol*.1));sol,q=integrate(root,True)
    if abs(sol.y[0,-1]-1)>max(2e-6,rtol*20):raise RuntimeError('endpoint mismatch')
    s=brentq(lambda s:float(sol.sol(s)[0]-.5),0,sol.t[-1]);u=a+delta*s;mid=np.sign(u)*np.expm1(abs(u))
    return float(q),float(mid)


def collocation_flux(soil,p0,p1,t0,t1,length,gravity=0.,tol=1e-7):
    """Independent collocation of inverse-coordinate BVP; mesh adapted by SciPy.
    Flux sign constraints match local_flux. Does not silently accept failures.
    """
    from scipy.integrate import solve_bvp
    if length<=0 or not np.isfinite([p0,p1,t0,t1,length,gravity]).all():raise ValueError('invalid local case')
    if abs(p1-p0-gravity*length)<1e-13:return 0.,(p0+p1)/2,0.
    if gravity and not p1-p0>gravity*length:raise ValueError('gravity reference limited to upward flux')
    a,b=np.sign([p0,p1])*np.log1p(np.abs([p0,p1])); d=b-a;direction=np.sign(d)
    scale=soil.ks*abs(p1-p0)/length
    def fun(s,x,param):
        u=a+d*s;p=np.sign(u)*np.expm1(abs(u));T=t0+(t1-t0)*np.clip(x[0],0,1);k=conductivity(soil,p,T)
        q=-direction*scale*np.exp(np.clip(param[0],-120,20));return np.atleast_2d(k*d*np.exp(abs(u))/(length*(gravity*k-q)))
    def bc(x0,x1,param):return np.array([x0[0],x1[0]-1])
    # Continuation from isothermal to prescribed linear T profile
    original=t1; t1=t0
    q0=isothermal_flux(soil,p0,p1,t0,length)
    if gravity:q0*=max(1-gravity*length/(p1-p0),1e-8)
    mesh=np.linspace(0,1,65); guess=mesh[None,:];param=[np.log(abs(q0)/scale)]
    for f in np.linspace(0,1,9):
        t1=t0+(original-t0)*f
        sol=solve_bvp(fun,bc,mesh,guess,p=param,tol=tol,max_nodes=10000)
        if not sol.success:raise RuntimeError(f'collocation fraction {f}: {sol.message}')
        mesh=sol.x;guess=sol.y;param=sol.p
    q=-direction*scale*np.exp(param[0]);s=brentq(lambda x:float(sol.sol(x)[0]-.5),0,1);u=a+d*s;mid=np.sign(u)*np.expm1(abs(u))
    return float(q),float(mid),float(max(sol.rms_residuals))


def direct_collocation_flux(soil,p0,p1,t0,t1,length,gravity=0.,tol=1e-7):
    """Physical-coordinate collocation, complementary to inverse shooting.
    Temperature linear and prescribed; scaled unknown flux, pressure variable.
    """
    from scipy.integrate import solve_bvp
    if length<=0 or not np.isfinite([p0,p1,t0,t1,length,gravity]).all():raise ValueError('invalid local case')
    if abs(p1-p0-gravity*length)<1e-13:return 0.,(p0+p1)/2,0.
    delta=p1-p0; scale=max(abs(delta),1.)
    # reference initial flux estimated by integrating resistance of linear total head
    x=np.linspace(0,1,129);p=p0+x*delta;T=t0+(t1-t0)*x;k=conductivity(soil,p,T)
    qscale=max(abs(gravity-delta/length)/np.mean(1/np.maximum(k,1e-100)),1e-100)
    def fun(x,y,param):
        pp=p0+scale*y[0];T=t0+(t1-t0)*x;k=conductivity(soil,pp,T)
        return np.atleast_2d(length/scale*(gravity-qscale*param[0]/np.maximum(k,1e-100)))
    def bc(a,b,param):return np.array([a[0],b[0]-delta/scale])
    # try two initial guesses; production closure never used
    for guess in (x*delta/scale, (p0+x*delta-p0)/scale):
        sol=solve_bvp(fun,bc,x,guess[None,:],p=[np.sign(gravity-delta/length)],tol=tol,max_nodes=12000)
        if sol.success:
            return float(qscale*sol.p[0]),float(p0+scale*sol.sol(.5)[0]),float(max(sol.rms_residuals))
    raise RuntimeError(sol.message)
