"""Continuous manufactured sources and independent local FV ledger reconstruction."""
import numpy as np
from .hydrothermal1d import RHO,LF,CW,BETA
from .heat2d import SIDES

def mms(s,time):
    """Smooth all-subzero, unsaturated continuum solution. No gravity, zero normal flux.
    Sources use analytic field derivatives and independently differentiated material law,
    not the grid flux operator. No kink at T=0 or h=0 in this manufactured solution.
    """
    g=s.grid;soil=s.soil;x,z=g.mesh;ax=np.pi/g.width;az=np.pi/g.height
    c=np.cos(ax*x)*np.cos(az*z);cx=-ax*np.sin(ax*x)*np.cos(az*z);cz=-az*np.cos(ax*x)*np.sin(az*z)
    # independent time dependence for the two variables
    A=.12*np.exp(-time/480);B=.009*np.exp(-time/310)
    h=-.5+A*c;t=-.025+B*c;ht=-A/480*c;tt=-B/310*c
    hx,hz=A*cx,A*cz;tx,tz=B*cx,B*cz
    hl=h+BETA*t;lx,lz=hx+BETA*tx,hz+BETA*tz
    def ret(v):return soil.residual+(soil.saturated-soil.residual)*(1+(-soil.alpha*v)**soil.n)**(-soil.m)
    def retprime(v):return (soil.saturated-soil.residual)*soil.m*soil.n*soil.alpha*(-soil.alpha*v)**(soil.n-1)*(1+(-soil.alpha*v)**soil.n)**(-soil.m-1)
    def mobility(a,b):
        l=ret(a+BETA*b);w=ret(a);se=(l-soil.residual)/(soil.saturated-soil.residual)
        return soil.ks*np.sqrt(se)*(1-(1-se**(1/soil.m))**soil.m)**2*10**(-soil.impedance*(w-l)/soil.saturated)
    k=mobility(h,t);dh=1e-4;dT=1e-6
    kh=(mobility(h-2*dh,t)-8*mobility(h-dh,t)+8*mobility(h+dh,t)-mobility(h+2*dh,t))/(12*dh)
    kt=(mobility(h,t-2*dT)-8*mobility(h,t-dT)+8*mobility(h,t+dT)-mobility(h,t+2*dT))/(12*dT)
    kx=kh*hx+kt*tx;kz=kh*hz+kt*tz
    divq=-s.mx*(kx*lx-k*(A+BETA*B)*ax**2*c)-s.mz*(kz*lz-k*(A+BETA*B)*az**2*c)
    qx=-s.mx*k*lx;qz=-s.mz*k*lz
    wt=retprime(h)*ht;Ht=soil.capacity*tt+RHO*LF*retprime(hl)*(ht+BETA*tt)
    divheat=(s.tx*ax**2+s.tz*az**2)*B*c+RHO*((LF+CW*t)*divq+CW*(qx*tx+qz*tz))
    return h,t,dict(water_source=wt+divq,heat_source=Ht+divheat)

def local_audit(s,h0,t0,h,t,dt,kw):
    """Reconstruct faces, divergence and storage using separate vectorized formulas.
    No calls to rates/net/compile. Supports both advection choices and existing boundary types.
    """
    g=s.grid;soil=s.soil;w0,_,_,_,_,H0=soil.pressure_state(h0,t0);w,l,i,hl,k,H=soil.pressure_state(h,t)
    def hm(a,b):return np.divide(2*a*b,a+b,out=np.zeros_like(a),where=a+b>0)
    qx=-hm((k*s.mx)[:,:-1],(k*s.mx)[:,1:])*np.diff(hl,axis=1)/g.dx
    qz=-hm((k*s.mz)[:-1,:],(k*s.mz)[1:,:])*(np.diff(hl,axis=0)/g.dz+s.gravity)
    fx=-hm(s.tx[:,:-1],s.tx[:,1:])*np.diff(t,axis=1)/g.dx
    fz=-hm(s.tz[:-1,:],s.tz[1:,:])*np.diff(t,axis=0)/g.dz
    if s.advection:
        for axis,q,f in [(1,qx,fx),(0,qz,fz)]:
            a,b=(t[:,:-1],t[:,1:]) if axis==1 else (t[:-1,:],t[1:,:])
            u=np.where(q>=0,a,b) if s.advection_scheme=='upwind' else (a+b)/2
            f+=RHO*q*(LF+CW*u)
    Qx=np.zeros((g.nz,g.nx+1));Qz=np.zeros((g.nz+1,g.nx));Fx=Qx.copy();Fz=Qz.copy()
    Qx[:,1:-1]=qx;Qz[1:-1,:]=qz;Fx[:,1:-1]=fx;Fz[1:-1,:]=fz
    for side in SIDES:
        sl={'left':(slice(None),0),'right':(slice(None),-1),'bottom':(0,slice(None)),'top':(-1,slice(None))}[side];tc=t[sl];horizontal=side in ('left','right');length=g.dx if horizontal else g.dz;sgn=1 if side in ('left','bottom') else -1
        wb=kw.get('water',{}).get(side);hb=kw.get('heat',{}).get(side);Tin=None
        if hb is not None and hb.kind=='temperature':Tin=np.broadcast_to(hb.value,tc.shape)
        if wb is not None and wb.temperature is not None:Tin=np.broadcast_to(wb.temperature,tc.shape)
        if wb is None:q=np.zeros(tc.shape)
        elif wb.kind=='flux':q=np.broadcast_to(wb.value,tc.shape)
        else:
            _,_,_,hlb,kb,_=soil.pressure_state(np.broadcast_to(wb.value,tc.shape),Tin)
            factor=(s.mx if horizontal else s.mz)[sl];dz=0 if horizontal else -sgn*length/2
            q=hm(k[sl],kb)*factor*((hlb-hl[sl])+s.gravity*dz)/(length/2)
        if hb is None:f=np.zeros(tc.shape)
        elif hb.kind=='flux':f=np.broadcast_to(hb.value,tc.shape).copy()
        else:f=(s.tx if horizontal else s.tz)[sl]*(np.broadcast_to(hb.value,tc.shape)-tc)/(length/2)
        if s.advection:f=f+RHO*q*(LF+CW*np.where(q>0,tc if Tin is None else Tin,tc))
        (Qx if horizontal else Qz)[sl]=sgn*q;(Fx if horizontal else Fz)[sl]=sgn*f
    dw=w-w0+dt*(np.diff(Qx,axis=1)/g.dx+np.diff(Qz,axis=0)/g.dz-np.asarray(kw.get('water_source',0)))
    de=H-H0+dt*(np.diff(Fx,axis=1)/g.dx+np.diff(Fz,axis=0)/g.dz-np.asarray(kw.get('heat_source',0)))
    return dict(local_water=float(np.max(np.abs(dw))),local_heat=float(np.max(np.abs(de))),local_scaled=float(max(np.max(np.abs(dw))/.1,np.max(np.abs(de))/soil.capacity)))

def jacobian_check(s,h,t):
    g=s.grid;bc=s.compile({},{});x=np.column_stack((np.arcsinh(h).ravel(),t.ravel())).ravel()
    def residual(y):
        a=np.sinh(y[::2]).reshape(g.shape);b=y[1::2].reshape(g.shape);qx,qz,fx,fz,qb,fb,w,l,i,H=s.rates(a,b,bc)
        return np.column_stack(((w-30/g.volume*s.net(qx,qz,qb)).ravel()/.1,(H-30/g.volume*s.net(fx,fz,fb)).ravel()/s.soil.capacity)).ravel()
    J=s.jacobian(residual,x).toarray();cols=[]
    for j in range(len(x)):
        a=x.copy();b=x.copy();a[j]+=2e-6;b[j]-=2e-6;cols.append((residual(a)-residual(b))/4e-6)
    ref=np.array(cols).T
    return dict(variables=len(x),max_abs=float(np.max(np.abs(J-ref))),relative_frobenius=float(np.linalg.norm(J-ref)/np.linalg.norm(ref)),nonzero=int(np.count_nonzero(ref)))
