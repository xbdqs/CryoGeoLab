"""Synthetic verification and lateral freeze/thaw scenarios, not experimental calibration."""
import argparse,json
from pathlib import Path
from dataclasses import asdict
import numpy as np
import pandas as pd
from .hydrothermal2d import Hydrothermal2D,Grid2D,WaterBoundary,Boundary,SIDES
from .pressure1d import PressureSoil,PressureColumn
from .hydrothermal1d import Boundary as B1,RHO,LF

def run(out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    scores=[];ledger=[];profiles=[];configs=[];patch=[]
    def simulate(name,s,h,t,end,dt,forcing,exact=None,group='',keep=(),meta=None):
        g=s.grid; x,z=g.mesh; v=g.volume;h=h.copy();t=t.copy();w,l,i,hl,k,H=s.soil.pressure_state(h,t); W0=w.sum()*v;E0=H.sum()*v
        configs.append(dict(case=name,group=group,**asdict(g),**asdict(s.soil),gravity=s.gravity,advection=s.advection,dt_s=dt,end_s=end,**(meta or {})))
        netw=nete=absw=abse=0.;accepted=rejected=0;maxit=0
        def save(time):
            w,l,i,hl,k,H=s.soil.pressure_state(h,t); trueh,truet=(exact(time) if exact is not None else (np.full(g.shape,np.nan),)*2)
            for j,a in np.ndindex(g.shape):
                profiles.append(dict(case=name,time_s=time,ix=a,iz=j,x_m=x[j,a],z_m=z[j,a],head_m=h[j,a],temperature_C=t[j,a],water=w[j,a],liquid=l[j,a],ice_equivalent=i[j,a],liquid_head_m=hl[j,a],K_m_s=k[j,a],H_J_m3=H[j,a],exact_head_m=trueh[j,a],exact_T_C=truet[j,a],mx=s.mx[j,a],mz=s.mz[j,a],kx=s.tx[j,a],kz=s.tz[j,a]))
            if group=='patch':
                water,heat=forcing(time); qx,qz,*_=s.rates(h,t,s.compile(water,heat));patch.append(dict(case=name,time_s=time,water_change_m2=float(w.sum()*v-W0),ice_kg_m=float(i.sum()*v*RHO),min_C=float(t.min()),mean_water=float(w.mean()),max_horizontal_flux_m_s=float(np.abs(qx).max()/g.dz),mean_abs_horizontal_flux_m_s=float(np.abs(qx).mean()/g.dz),negative_area_m2=float(np.sum(t<0)*v)))
        save(0.)
        def advance(start,duration):
            nonlocal h,t,netw,nete,absw,abse,accepted,rejected,maxit
            time=start+duration;water,heat=forcing(time)
            try:a,b,d=s.step(h,t,duration,water,heat)
            except RuntimeError:
                rejected+=1
                if duration/2<2.:raise
                advance(start,duration/2);advance(start+duration/2,duration/2);return
            h,t=a,b;accepted+=1;maxit=max(maxit,d['iterations'])
            netw+=sum(d[f'water_{p}'] for p in SIDES)+d['water_source'];nete+=sum(d[f'heat_{p}'] for p in SIDES)+d['heat_source']
            absw+=sum(abs(d[f'water_{p}']) for p in SIDES)+abs(d['water_source']);abse+=sum(abs(d[f'heat_{p}']) for p in SIDES)+abs(d['heat_source'])
            w,_,_,_,_,H=s.soil.pressure_state(h,t)
            ledger.append(dict(case=name,step=accepted,time_s=time,dt_s=duration,water_m2=float(w.sum()*v),energy_J_m=float(H.sum()*v),initial_water_m2=W0,initial_energy_J_m=E0,cumulative_water_m2=netw,cumulative_heat_J_m=nete,cumulative_abs_water_m2=absw,cumulative_abs_heat_J_m=abse,**d))
        n=int(round(end/dt));assert np.isclose(n*dt,end)
        for j in range(1,n+1):
            advance((j-1)*dt,dt)
            if j==n or j in keep:save(j*dt)
        w,l,i,hl,k,H=s.soil.pressure_state(h,t); eh,et=exact(end) if exact else (np.full(g.shape,np.nan),)*2
        rmsh=float(np.sqrt(np.mean((h-eh)**2)));rmst=float(np.sqrt(np.mean((t-et)**2)))
        score=dict(case=name,group=group,head_rmse_m=rmsh,T_rmse_C=rmst,head_max_error_m=float(np.max(np.abs(h-eh))),T_max_error_C=float(np.max(np.abs(t-et))),accepted=accepted,rejected=rejected,max_iterations=maxit,water_residual_m2=float(w.sum()*v-W0-netw),energy_residual_J_m=float(H.sum()*v-E0-nete),net_water_m2=netw,ice_kg_m=float(i.sum()*v*RHO),min_C=float(t.min()))
        scores.append(score);print(name,score,flush=True);return h,t
    g=Grid2D(.4,.2,12,8);x,z=g.mesh; soil=PressureSoil(); h=-1-z;t=np.full(g.shape,2.)
    simulate('hydrostatic',Hydrothermal2D(g,soil),h,t,3600,600,lambda t:({},{}),lambda time:(h,t),group='steady')
    # Positive-pressure storage branch; T=0 makes advective latent heat cancel
    # storage latent heat exactly, leaving independent linear diffusion in head.
    # With gravity off, insulated cosine solution has exact continuum decay.
    soil=PressureSoil(ks=1e-7,specific_storage=.001);end=600.
    for n in (8,16,32):
        g=Grid2D(1.,.6,n,n);x,z=g.mesh;mx=1.5;mz=.7;mode=np.cos(np.pi*x/g.width)*np.cos(np.pi*z/g.height);lam=soil.ks/soil.specific_storage*(mx*(np.pi/g.width)**2+mz*(np.pi/g.height)**2)
        exact=lambda time:(1+.2*mode*np.exp(-lam*time),np.zeros(g.shape))
        h,t=exact(0);simulate(f'diffusion_{n}',Hydrothermal2D(g,soil,mx,mz,gravity=False),h,t,end,150/(n/8)**2,lambda time:({},{}),exact,group='diffusion')
    # Positive-head affine steady hydraulic flow with zero thermal gradient, T=0.
    g=Grid2D(1.,.6,12,8);x,z=g.mesh;h=1.5-.5*x;t=np.zeros(g.shape)
    simulate('affine_head',Hydrothermal2D(g,soil,gravity=False),h,t,600,60,lambda time:({'left':WaterBoundary('head',1.5,0.),'right':WaterBoundary('head',1.,0.)},{}),lambda time:(h,t),group='steady')
    # 1-D equivalence: reverse depth-positive one-dimensional arrays.
    g=Grid2D(.2,.1,6,20);soil=PressureSoil();s=Hydrothermal2D(g,soil);c=PressureColumn(g.height,g.nz,soil,scheme='harmonic');a=np.full(g.nz,-1.);b=np.full(g.nz,.5)
    for _ in range(40):a,b,_=c.step(a,b,60,B1(-3.,0.),B1(.5,-1e-8,.5))
    exact=lambda time:(np.broadcast_to(a[::-1,None],g.shape),np.broadcast_to(b[::-1,None],g.shape)) if time==2400 else (np.full(g.shape,-1.),np.full(g.shape,.5))
    simulate('reduction_1d',s,np.full(g.shape,-1.),np.full(g.shape,.5),2400,60,lambda time:({'bottom':WaterBoundary('flux',1e-8,.5)},{'top':Boundary('temperature',-3.),'bottom':Boundary('temperature',.5)}),exact,group='reduction')
    # Lateral freezing: smooth localized cooling, later warming. Heterogeneous
    # hydraulic and thermal conductivities in central inclusion. Synthetic only.
    for name,n,opening,mobility in [('closed20',20,False,1.),('open20',20,True,1.),('open40',40,True,1.),('no_lateral20',20,True,0.)]:
        g=Grid2D(.3,.18,n,3*n//5);x,z=g.mesh;inc=(x>=.09)&(x<.21)&(z>=.06)&(z<.12)
        soil=PressureSoil(ks=2e-6,impedance=5.);s=Hydrothermal2D(g,soil,kx_factor=mobility*np.where(inc,.1,1.),kz_factor=np.where(inc,.2,1.),thermal_x=np.where(inc,.6,1.5),thermal_z=np.where(inc,.6,1.5))
        h=-1-z;t=np.full(g.shape,.5);dt=120 if n==20 else 60
        def forcing(time):
            top=.5-3.5*np.exp(-((g.x-.15)/.07)**2) if time<=3600 else np.full(n,2.)
            return ({'bottom':WaterBoundary('head',-.6,.5)} if opening else {},{'top':Boundary('temperature',top),'bottom':Boundary('temperature',.5)})
        simulate(name,s,h,t,7200,dt,forcing,group='patch',keep=[int(1800/dt),int(3600/dt),int(5400/dt)],meta=dict(open=opening,lateral_multiplier=mobility))
    for name,rows in [('scores',scores),('ledger',ledger),('profiles',profiles),('config',configs),('patch_metrics',patch)]:pd.DataFrame(rows).to_csv(out/f'{name}.csv',index=False)
    d=pd.DataFrame(scores);e=d[d.group=='diffusion'].head_rmse_m.to_numpy();orders=np.log2(e[:-1]/e[1:]);pd.DataFrame(dict(case=['diffusion_16','diffusion_32'],order=orders)).to_csv(out/'convergence.csv',index=False)
    summary=dict(cases=len(scores),accepted=int(d.accepted.sum()),rejected=int(d.rejected.sum()),profiles=len(profiles),max_water_residual_m2=float(d.water_residual_m2.abs().max()),max_heat_residual_J_m=float(d.energy_residual_J_m.abs().max()),diffusion_orders=orders.tolist());(out/'summary_v0941.json').write_text(json.dumps(summary,indent=2)+'\n');print(summary)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);run(p.parse_args().out)
