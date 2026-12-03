"""Separate prescribed-flow thermal FVM benchmark adapter, not full TH solver.
Piecewise-linear enthalpy inversion, Kirchhoff conduction and upwind advection.
T1: Tubini et al. 2021 Table F1; TH1: Kurylyk et al. 2014 Eq 33.
"""
import numpy as np
from scipy.linalg import solve_banded
from scipy.optimize import least_squares,brentq
from scipy.special import erf,erfc,erfcx

class ThermalLaw:
    def __init__(self,tm,latent,capacities,conductivities):
        self.tm=float(tm); self.L=float(latent);self.c=np.array(capacities,float);self.k=np.array(conductivities,float)
        if tm>0 or latent<=0 or self.c.shape!=(3,) or self.k.shape!=(3,) or np.any(self.c<=0) or np.any(self.k<=0):raise ValueError('law')
        self.hm=self.c[0]*self.tm;self.cm=self.c[1]+latent/(-tm) if tm<0 else np.inf;self.hl=self.hm+self.c[1]*(-tm)+latent
    def state(self,H):
        H=np.asarray(H);cold=H<self.hm;warm=H>self.hl
        T=np.where(cold,self.tm+(H-self.hm)/self.c[0],np.where(warm,(H-self.hl)/self.c[2],self.tm+(H-self.hm)/self.cm))
        dT=np.where(cold,1/self.c[0],np.where(warm,1/self.c[2],1/self.cm))
        frac=np.clip((H-self.hm)/(self.hl-self.hm),0,1)
        return T,dT,frac
    def enthalpy(self,T):
        T=np.asarray(T);return np.where(T<self.tm,self.hm+self.c[0]*(T-self.tm),np.where(T>=0,self.hl+self.c[2]*T,self.hm+self.cm*(T-self.tm))) if self.tm<0 else np.where(T<0,self.c[0]*T,self.hl+self.c[2]*T)
    def potential(self,T):
        T=np.asarray(T);return self.k[2]*np.maximum(T,0)+self.k[1]*np.clip(T,self.tm,0)+self.k[0]*np.minimum(T-self.tm,0)
    def conductivity(self,T):return np.where(T<self.tm,self.k[0],np.where(T>0,self.k[2],self.k[1]))

class ThermalFV:
    def __init__(self,length,n,law,adv=0.):
        self.n=n;self.dz=length/n;self.z=(np.arange(n)+.5)*self.dz;self.law=law;self.adv=adv
        if adv<0:raise ValueError('adapter uses downward prescribed flow only')
    def flux(self,H,top,bottom):
        T,_,_=self.law.state(H);p=self.law.potential(T);a=self.adv;d=self.dz
        return np.r_[2*(self.law.potential(top)-p[0])/d+a*top,(p[:-1]-p[1:])/d+a*T[:-1],2*(p[-1]-self.law.potential(bottom))/d+a*T[-1]]
    def step(self,old,dt,top,bottom):
        h=old.copy();d=self.dz;fac=dt/d
        def residual(x):
            q=self.flux(x,top,bottom);return x-old-fac*(q[:-1]-q[1:])
        for it in range(100):
            r=residual(h);norm=np.max(abs(r))
            if norm<.005:
                q=self.flux(h,top,bottom);return h,float((h-old).sum()*d-dt*(q[0]-q[-1])),float(dt*(q[0]-q[-1]))
            T,dT,_=self.law.state(h);dp=self.law.conductivity(T)*dT
            # At exactly 0 in a non-sharp law use warm side only if H exceeds hl.
            if self.law.tm<0:dp=np.where(h>=self.law.hl,self.law.k[2]*dT,dp)
            lower=fac*(dp/d+self.adv*dT);upper=fac*dp/d
            ab=np.zeros((3,self.n));ab[0,1:]=-upper[1:];ab[2,:-1]=-lower[:-1];ab[1]=1+lower+upper;ab[1,0]+=upper[0];ab[1,-1]+=upper[-1]
            delta=solve_banded((1,1),ab,-r,check_finite=False)
            for j in range(32):
                x=h+delta*2.**(-j)
                if np.max(abs(residual(x)))<norm: h=x;break
            else:raise RuntimeError('thermal line search')
        raise RuntimeError('thermal iterations')
    def run(self,H,end,dt,top,bottom,checkpoints):
        t=0.;res=0.;energy=0.;out=[];steps=0;rejected=0
        for stop in sorted(set(checkpoints+[end])):
            while t<stop-1e-7:
                step=min(dt,stop-t)
                while True:
                    try:hn,r,e=self.step(H,step,top,bottom);break
                    except RuntimeError:
                        step/=2;rejected+=1
                        if step<.01:raise
                H=hn;t+=step;steps+=1;res+=r;energy+=abs(e)
            out.append((stop,H.copy(),res,energy,steps,rejected))
        return out

def t1_law(tm):return ThermalLaw(tm,1680*334560*(.2-.0782),[690030]*3,[3.462696,2.939946,2.417196])
def t1_exact(z,t,tm):
    # Solve continuity of heat flux at both interfaces in similarity coordinate x/(2 sqrt(t)).
    law=t1_law(tm);a,b,c=law.k/np.array([law.c[0],law.cm,law.c[2]]);ks,km,kw=law.k
    def fun(v):
        x=np.exp(v[0]);y=x+np.exp(v[1]);p=x/np.sqrt(a);u=x/np.sqrt(b);g=y/np.sqrt(b);j=y/np.sqrt(c);D=erfc(u)-erfc(g)
        return [np.log(ks*(tm+6)/(np.sqrt(a)*erf(p)))-p*p-(np.log(km*(-tm)/(np.sqrt(b)*D))-u*u),np.log(km*(-tm)/(np.sqrt(b)*D))-g*g-np.log(kw*4/(np.sqrt(c)*erfcx(j)))]
    gamma,psi={-.1:(5.616,.158),-1.:(2.060,.137),-4.:(1.397,.061)}[float(tm)]
    x=psi*np.sqrt(a);y=gamma*np.sqrt(b);sol=least_squares(fun,np.log([x,y-x]),xtol=1e-13,gtol=1e-13,ftol=1e-13);
    if not sol.success or np.max(abs(np.array(fun(sol.x))))>1e-8:raise RuntimeError('similarity roots')
    x=np.exp(sol.x[0]);y=x+np.exp(sol.x[1]);s1=2*x*np.sqrt(t);s2=2*y*np.sqrt(t);u=np.asarray(z)/(2*np.sqrt(t));D=erfc(x/np.sqrt(b))-erfc(y/np.sqrt(b))
    T=np.where(u<x,-6+(tm+6)*erf(u/np.sqrt(a))/erf(x/np.sqrt(a)),np.where(u<y,tm+(-tm)*(erfc(x/np.sqrt(b))-erfc(u/np.sqrt(b)))/D,4-4*erfc(u/np.sqrt(c))/erfc(y/np.sqrt(c))))
    return T,s1,s2

def th1_reference(t,velocity):
    v=velocity/(365.25*86400);C=3.201e6;k=1.839;adv=v*4.182e6;vt=adv/C;alpha=k/C;st=C/(.5*1000*334000);b=vt/alpha
    return brentq(lambda x:x+np.expm1(-b*x)/b-vt*st*t,0,10.)
