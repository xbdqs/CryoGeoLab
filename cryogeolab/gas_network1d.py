"""Conservative 1-D trapped/mobile gas + compliant water reservoir prototype.
Positive air fraction branch; no cavitation, gas dissolution or zero-gas transition.
Reference volumes, gauge Pa, SI; reservoir temperature externally prescribed.
"""
from dataclasses import dataclass
import numpy as np
from scipy.optimize import root
from .retained_air1d import RetainedAirSoil
from .coupled_ice1d import CoupledIceColumn, IceOptions, Boundary, RHO, RHO_I, LF, CW, T0, G
PATM=101325.; RA=287.05; CPA=1005.

@dataclass(frozen=True)
class GasSoil(RetainedAirSoil):
    gas_mobility: float=0. # intrinsic permeability / viscosity, m2/(Pa s)
    capillary_freezing: bool=False
    def __post_init__(self):
        super().__post_init__()
        if np.any(np.asarray(self.ceiling)!=1) or self.gas_mobility<0 or not np.isfinite(self.gas_mobility):raise ValueError('gas model requires ceiling=1, nonnegative mobility')
    def logcap(self,s):
        s=np.asarray(s,float)
        if np.any((s<=self.residual_saturation)|(s>=1)):raise ValueError('positive gas branch requires Sr<S<1')
        v=self.retention_exponent
        return np.log(np.expm1(-np.log((s-self.residual_saturation)/(1-self.residual_saturation))/(1-1/v)))/v
    def gas_state(self,p,t,c,check=True):
        p,t,c=np.broadcast_arrays(np.asarray(p,float),np.asarray(t,float),np.asarray(c,float))
        v=self.retention_exponent;u=np.exp(np.clip(c,-40,30));pa=p+self.air_entry+self.suction_scale*u
        S=self.residual_saturation+(1-self.residual_saturation)*np.exp(-(1-1/v)*np.logaddexp(0,v*np.log(u)))
        suction=(p-pa) if self.capillary_freezing else np.minimum(p,0.)
        delta=np.maximum(-t+self.pressure_shift*suction*T0/(RHO*LF),0.)
        x=self.max_ice*(-np.expm1(-delta/self.freeze_scale));pi=RHO_I*(p/RHO-LF*np.minimum(t,0)/T0)
        rw=RHO*(1+p/self.kw);ri=RHO_I*(1+pi/self.ki)
        if np.any(rw<=0) or np.any(ri<=0) or np.any(t<=-T0):raise ValueError('density or temperature')
        aw=(1-x)/rw;ai=x/ri;vv=aw+ai
        mix=S*(aw*p+self.ice_weight*ai*pi)/vv+(1-S)*pa
        e=np.zeros_like(p) if self.rigid else (self.biot*mix-self.load)/self.modulus
        J=1+e;P=self.n0+e
        if np.any(P<=0) or np.any(J<=0):raise ValueError('pore volume')
        m=P*S/vv;L=m*(1-x);I=m*x;vl=L/rw;vi=I/ri;va=P*(1-S);n=P/J
        rg=(PATM+pa)/(RA*(T0+t));ma=rg*va
        H=((1-self.n0)*self.capacity_solid+L*CW+I*2100.+ma*CPA)*t+L*LF
        k=np.exp(((1-self.n0)*np.log(self.conductivity_solid)+vl*np.log(.57)+vi*np.log(2.2)+va*np.log(self.conductivity_air))/J)
        K=self.ks*(vl/P)**3*(n/self.n0)**3*((1-self.n0)/(1-n))**2
        Kg=self.gas_mobility*(1-S)**3
        valid=(p>=-self.tension_limit)&(pa+PATM>0)&(va>1e-12)&(abs(e)<=.15)&(abs(p/self.kw)<=.05)&((x==0)|(abs(pi/self.ki)<=.05))&np.isfinite(ma)&(c>-40)&(c<30)
        if check and not np.all(valid):raise ValueError(f'gas branch range: pw {p.min():g}, pa {pa.min():g}, air {va.min():g}, strain {abs(e).max():g}')
        return dict(p=p,t=t,c=c,pa=pa,rg=rg,gas=ma,Kg=Kg,pi=pi,x=x,rw=rw,ri=ri,m=m,L=L,I=I,vl=vl,vi=vi,va=va,S=S,J=J,n=n,e=e,mix=mix,H=H,k=k,K=K,valid=valid)

@dataclass(frozen=True)
class Reservoir:
    capacity: float=1e-4 # kg/(m2 Pa), linear hydraulic compliance
    mass0: float=10. # kg/m2 at zero gauge
    feed_conductance: float=0. # kg/(m2 s Pa)
    feed_pressure: float=0.
    def __post_init__(self):
        if not np.isfinite(list(vars(self).values())).all() or self.capacity<=0 or self.mass0<=0 or self.feed_conductance<0:raise ValueError('reservoir')
    def mass(self,p):return self.mass0+self.capacity*p
    def feed(self,p):return self.feed_conductance*(self.feed_pressure-p)

class GasNetworkColumn(CoupledIceColumn):
    def __init__(self,length,cells,soil=GasSoil(),options=IceOptions(),reservoir=None,vent_top=None,vent_bottom=None):
        super().__init__(length,cells,soil,options);self.reservoir=reservoir;self.vents=(vent_top,vent_bottom)
        if any(v is not None and v<=-PATM for v in self.vents):raise ValueError('vent pressure')
    def gas_state(self,p,t,c,s,check=True):
        a=self.soil.gas_state(p,t,c,check);s=np.broadcast_to(np.asarray(s,float),a['m'].shape)
        if np.any(s<0):raise ValueError('negative lens')
        v=s/RHO_I;j=a['J']+v;a.update(matrix_J=a['J'],matrix_m=a['m'],matrix_I=a['I'],lens=s,lens_volume=v)
        a['k']=j/(a['J']/a['k']+v/2.2);a['K']*= (a['J']/j)**2;a['Kg']*= (a['J']/j)**2
        a['J']=j;a['H']+=s*2100*t;a['m']=a['m']+s;a['I']=a['I']+s;a['bulk_strain']=j-1;a['bulk_n']=1-(1-self.soil.n0)/j
        if check and np.any(abs(j-1)>.15):raise ValueError('bulk strain')
        return a
    def all_flux(self,a,top,bottom,pr):
        if self.reservoir is not None:bottom=Boundary(bottom.temperature,pr)
        q,f=super().flux(a,top,bottom);D=a['J']*self.dx;kg=a['Kg'];pa=a['pa'];rg=a['rg'];t=a['t'];g=np.zeros(self.cells+1)
        if self.cells>1:
            r=D[:-1]/(2*np.maximum(kg[:-1],1e-300))+D[1:]/(2*np.maximum(kg[1:],1e-300))
            v=np.where((kg[:-1]>0)&(kg[1:]>0),(pa[:-1]-pa[1:])/r,0.)
            g[1:-1]=v*np.where(v>=0,rg[:-1],rg[1:]);f[1:-1]+=g[1:-1]*CPA*np.where(v>=0,t[:-1],t[1:])
        for j,b,sgn,pv in [(0,top,1,self.vents[0]),(-1,bottom,-1,self.vents[1])]:
            if pv is not None and kg[j]>0:
                v=sgn*2*kg[j]*(pv-pa[j])/D[j];inflow=sgn*v>=0
                g[j]=v*((PATM+pv)/(RA*(T0+b.temperature)) if inflow else rg[j]);f[j]+=g[j]*CPA*(b.temperature if inflow else t[j])
        return q,g,f
    def step_network(self,p,t,c,s,pr,dt,top,bottom):
        old=self.gas_state(p,t,c,s);candidate,_=self.increment(old,dt,top,bottom);n=self.cells;net=self.reservoir
        def transfer(tt):
            # Lagged fringe rate, new-temperature gate and bounded melting.
            growth=candidate*np.clip(-tt/.02,0.,1.)
            melt=s*(-np.expm1(-self.options.melt_rate*np.maximum(tt,0.)*dt))
            return s+growth-melt,growth,melt
        def unpack(y):
            a=y[:3*n].reshape(n,3);return a[:,0]*1e5,a[:,1],a[:,2],y[-1]*1e5 if net else pr
        def res(y):
            pp,tt,cc,rr=unpack(y);sn,_,_=transfer(tt);a=self.gas_state(pp,tt,cc,sn,False);q,g,f=self.all_flux(a,top,bottom,rr)
            r=np.empty((n,3));r[:,0]=(a['m']-old['m']-dt/self.dx*(q[:-1]-q[1:]))/10;r[:,1]=(a['H']-old['H']-dt/self.dx*(f[:-1]-f[1:]))/1e7;r[:,2]=(a['gas']-old['gas']-dt/self.dx*(g[:-1]-g[1:]))/.02
            return np.r_[r.ravel(),(net.capacity*(rr-pr)-dt*(q[-1]+net.feed(rr)))/.1] if net else r.ravel()
        y=np.column_stack([p/1e5,t,c]).ravel();y=np.r_[y,pr/1e5] if net else y
        sol=root(res,y,method='hybr',options={'band':(5,5),'xtol':1e-10,'maxfev':600});err=float(np.max(abs(res(sol.x))))
        if not np.isfinite(err) or err>2e-9:raise RuntimeError(f'nonlinear residual {err:g}')
        pp,tt,cc,rr=unpack(sol.x);sn,growth,melt=transfer(tt);a=self.gas_state(pp,tt,cc,sn);q,g,f=self.all_flux(a,top,bottom,rr)
        if net and (net.mass(rr)<=0 or rr<=-PATM):raise ValueError('reservoir depleted or pressure invalid')
        return pp,tt,cc,sn,rr,growth,melt,dt*(q[0]-q[-1]),dt*(g[0]-g[-1]),dt*(f[0]-f[-1]),dt*(q[0]+net.feed(rr)) if net else dt*(q[0]-q[-1]),err
    def integrate_network(self,p,t,saturation,end,dt,boundary,outputs=None,pr=0.,min_dt=.05):
        n=self.cells;p=np.broadcast_to(p,(n,)).astype(float).copy();t=np.broadcast_to(t,(n,)).astype(float).copy();c=np.broadcast_to(self.soil.logcap(saturation),(n,)).copy();s=np.zeros(n);grown=s.copy();melted=s.copy();net=self.reservoir
        if net and (net.mass(pr)<=0 or pr<=-PATM):raise ValueError('invalid initial reservoir')
        a=self.gas_state(p,t,c,s);m0=a['m'].sum()*self.dx;gas0=a['gas'].sum()*self.dx;H0=a['H'].sum()*self.dx;J0=a['J'].sum()*self.dx;R0=net.mass(pr) if net else 0.
        time=mass=gas=heat=external=0.;accepted=rejected=0;records=[];profiles=[];maxerr=0.
        targets=sorted(set([0.,float(end)]+list(outputs or [])))
        if targets[0]<0 or targets[-1]>end or dt<=0 or end<=0:raise ValueError('times')
        def store():
            a=self.gas_state(p,t,c,s);edges=np.r_[0,np.cumsum(a['J']*self.dx)];M=a['m'].sum()*self.dx;A=a['gas'].sum()*self.dx;H=a['H'].sum()*self.dx;R=net.mass(pr) if net else 0.
            records.append(dict(time_s=time,water_kg_m2=M,gas_kg_m2=A,net_water_kg_m2=mass,net_gas_kg_m2=gas,net_heat_J_m2=heat,external_water_kg_m2=external,reservoir_mass_kg_m2=R,reservoir_pressure_pa=pr,mass_residual_kg_m2=M-m0-mass,gas_residual_kg_m2=A-gas0-gas,heat_residual_J_m2=H-H0-heat,network_residual_kg_m2=M-m0+R-R0-external,heave_mm=(edges[-1]-J0)*1000,lens_kg_m2=s.sum()*self.dx,air_mm=a['va'].sum()*self.dx*1000,min_saturation=a['S'].min(),max_saturation=a['S'].max(),min_pw_pa=p.min(),max_pa_pa=a['pa'].max(),accepted=accepted,rejected=rejected,max_nonlinear_residual=maxerr))
            for j in range(n):profiles.append(dict(time_s=time,cell=j,depth_m=(edges[j]+edges[j+1])/2,grown=grown[j],melted=melted[j],**{k:float(v[j]) for k,v in a.items()}))
        store()
        for target in targets[1:]:
            while time<target-1e-9:
                step=min(dt,target-time)
                while True:
                    try:pp,tt,cc,sn,rr,gg,mm,dm,dg,dh,de,err=self.step_network(p,t,c,s,pr,step,*boundary(time+step));break
                    except (ValueError,RuntimeError,FloatingPointError) as exc:
                        rejected+=1;step*=.5
                        if step<min_dt:raise RuntimeError(f't={time:g}: {exc}') from exc
                p,t,c,s,pr=pp,tt,cc,sn,rr;grown+=gg;melted+=mm;time+=step;mass+=dm;gas+=dg;heat+=dh;external+=de;accepted+=1;maxerr=max(maxerr,err)
            time=target;store()
        return records,profiles
