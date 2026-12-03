"""Numerical verification, synthetic only. No external reference datasets."""
import argparse,json,time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.integrate import quad
from .hydrothermal2d import Hydrothermal2D,Grid2D,WaterBoundary,Boundary,SIDES
from .pressure1d import PressureSoil
from .hydrothermal1d import RHO,LF
from .adaptive2d import integrate,ErrorControl
from .verify2d import mms,local_audit,jacobian_check

def run(out,only_patch=None):
    out=Path(out);out.mkdir(exist_ok=True,parents=True);scores=[];ledger=[];trace=[];profiles=[];spatial=[];jac=[];faces=[];metrics=[]
    def simulate(name,s,h,t,end,dt,forcing,adaptive=None,events=(),exact=None,save=False):
        g=s.grid;v=g.volume;last=0.;failure="";failed_dt=np.nan;failed_at=np.nan;w0,_,_,_,_,H0=s.soil.pressure_state(h,t);W0=w0.sum()*v;E0=H0.sum()*v;netw=nete=0.;rejected=0;steps=0
        def accept(time,d,h0,t0,a,b,l,kw):
            nonlocal netw,nete,steps,last
            last=time;steps+=1;netw+=sum(l['water_'+side] for side in SIDES)+l['water_source'];nete+=sum(l['heat_'+side] for side in SIDES)+l['heat_source'];w,_,i,_,_,H=s.soil.pressure_state(a,b)
            check=local_audit(s,h0,t0,a,b,d,kw)
            ledger.append(dict(case=name,time_s=time,dt_s=d,cumulative_water_residual_m2=float(w.sum()*v-W0-netw),cumulative_heat_residual_J_m=float(H.sum()*v-E0-nete),**check,**l))
            if any(abs(time-e)<1e-7 for e in (*events,end)):
                metrics.append(dict(case=name,time_s=time,water_L_m=1000*netw,ice_kg_m=float(i.sum()*v*RHO),min_T_C=float(b.min()),max_head_m=float(a.max()),min_head_m=float(a.min())))
                if save:
                    x,z=g.mesh;prof=dict(case=name,time_s=time,nx=g.nx,nz=g.nz)
                    for xx,zz,hh,tt,ww,ii in zip(x.ravel(),z.ravel(),a.ravel(),b.ravel(),w.ravel(),i.ravel()):profiles.append(dict(**prof,x_m=xx,z_m=zz,head_m=hh,T_C=tt,water=ww,ice=ii))
        if adaptive is not None:
            h,t,tr=integrate(s,h,t,0,end,forcing,dt=dt,min_dt=.02,max_dt=max(dt,240.),control=adaptive,on_accept=accept,events=events)
            trace.extend(dict(case=name,**r) for r in tr);rejected=sum(not r['accepted'] for r in tr)
        else:
            def advance(time,d):
                nonlocal h,t,rejected,failed_dt,failed_at
                kw=forcing(time+d)
                try:a,b,l=s.step(h,t,d,**kw)
                except RuntimeError:
                    rejected+=1
                    if d/2<.02:
                        failed_dt=d;failed_at=time;raise
                    advance(time,d/2);advance(time+d/2,d/2);return
                accept(time+d,d,h,t,a,b,l,kw);h,t=a,b
            for j in range(round(end/dt)):
                try:advance(j*dt,dt)
                except RuntimeError as exc:
                    if not name.startswith('patch_'):raise
                    failure=str(exc);print(name,'STOP',last,failed_at,failed_dt,failure,flush=True);break
                if name.startswith('patch_') and (j+1)*dt in (1800,3600,5400,7200):print(name,'checkpoint',(j+1)*dt,flush=True)
            if failure and save:
                w,_,i,_,_,H=s.soil.pressure_state(h,t);x,z=g.mesh
                for xx,zz,hh,tt,ww,ii in zip(x.ravel(),z.ravel(),h.ravel(),t.ravel(),w.ravel(),i.ravel()):profiles.append(dict(case=name,time_s=last,nx=g.nx,nz=g.nz,x_m=xx,z_m=zz,head_m=hh,T_C=tt,water=ww,ice=ii))
        e1=e2=np.nan
        if exact is not None:
            a,b=exact;e1=float(np.sqrt(np.mean((h-a)**2)));e2=float(np.sqrt(np.mean((t-b)**2)))
        w,_,i,_,_,H=s.soil.pressure_state(h,t);score=dict(case=name,status="stopped" if failure else "complete",last_time_s=last,failed_time_s=failed_at,failed_dt_s=failed_dt,failure=failure,nx=g.nx,nz=g.nz,dt_initial_s=dt,accepted_substeps=steps,rejected_trials=rejected,head_rmse=e1,T_rmse=e2,water_residual_m2=float(w.sum()*v-W0-netw),heat_residual_J_m=float(H.sum()*v-E0-nete),water_L_m=netw*1000,ice_kg_m=float(i.sum()*v*RHO),min_T_C=float(t.min()))
        scores.append(score);print(name,score,flush=True);return h,t
    if only_patch is None:
        soil=PressureSoil(ks=2e-6,impedance=3.)
        for scheme in ('upwind','centered'):
            for n in (8,16,32,64):
                g=Grid2D(.3,.2,n,n);s=Hydrothermal2D(g,soil,1.3,.7,1.4,1.1,gravity=False,advection_scheme=scheme);h,t,kw=mms(s,60.)
                qx,qz,fx,fz,qb,fb,*_=s.rates(h,t,s.compile({},{}));# spatial truncation: exact time derivative reconstructed independently via centered time differences
                hp,tp,_=mms(s,60.01);hm,tm,_=mms(s,59.99);wp,_,_,_,_,Hp=soil.pressure_state(hp,tp);wm,_,_,_,_,Hm=soil.pressure_state(hm,tm)
                rw=(wp-wm)/.02-s.net(qx,qz,qb)/g.volume-kw['water_source'];re=(Hp-Hm)/.02-s.net(fx,fz,fb)/g.volume-kw['heat_source'];spatial.append(dict(scheme=scheme,n=n,water_RMSE=float(np.sqrt(np.mean(rw**2))),heat_RMSE=float(np.sqrt(np.mean(re**2)))))
            for n in (8,16,32):
                g=Grid2D(.3,.2,n,n);s=Hydrothermal2D(g,soil,1.3,.7,1.4,1.1,gravity=False,advection_scheme=scheme);h,t,_=mms(s,0);a,b,_=mms(s,120);simulate(f'mms_{scheme}_{n}',s,h,t,120,15/(n/8)**2,lambda time:mms(s,time)[2],exact=(a,b))
        g=Grid2D(.3,.2,8,8);s=Hydrothermal2D(g,soil,1.3,.7,1.4,1.1,gravity=False);h,t,_=mms(s,0)
        # fixed-grid time convergence against a fine numerical reference, not continuum error
        ref=simulate('time_reference',s,h,t,120,.46875,lambda time:mms(s,time)[2])
        for d in (30.,15.,7.5,3.75):simulate(f'time_{d:g}',s,h,t,120,d,lambda time:mms(s,time)[2],exact=ref)
        for name,scale in [('adaptive_loose',1.),('adaptive_tight',.25)]:
            c=ErrorControl(head=.002*scale,temperature=.0002*scale,water=2e-5*scale,ice=2e-5*scale,relative=0.0001*scale)
            simulate(name,s,h,t,120,60,lambda time:mms(s,time)[2],adaptive=c,exact=ref)
        for mode in ('upwind','centered'):
            gg=Grid2D(.3,.2,5,4);ss=Hydrothermal2D(gg,soil,gravity=False,advection_scheme=mode);hh,tt,_=mms(ss,0);jac.append(dict(scheme=mode,**jacobian_check(ss,hh,tt)))
        # independent isothermal horizontal Kirchhoff potential benchmark: harmonic vs integral mobility
        for T in (0.2,-.01,-.03):
            for delta in (.1,.5,1.,2.):
                a=-.5;b=a-delta;ka=float(soil.pressure_state(a,T)[4]);kb=float(soil.pressure_state(b,T)[4]);refk=quad(lambda h:float(soil.pressure_state(h,T)[4]),b,a,epsabs=1e-19)[0]/delta
                harm=2*ka*kb/(ka+kb);faces.append(dict(T_C=T,head_left=a,head_right=b,reference_K=refk,harmonic_K=harm,relative_error=(harm-refk)/refk))
    # Three nested meshes: same inclusion and smooth spatial cooling as v0941.
    for n in ((20,40,80) if only_patch is None else (only_patch,)):
        g=Grid2D(.3,.18,n,3*n//5);x,z=g.mesh;inc=(x>=.09)&(x<.21)&(z>=.06)&(z<.12);soil2=PressureSoil(ks=2e-6,impedance=5.)
        s=Hydrothermal2D(g,soil2,np.where(inc,.1,1.),np.where(inc,.2,1.),np.where(inc,.6,1.5),np.where(inc,.6,1.5),kink_aware=n>=60);h=-1-z;t=np.full(g.shape,.5)
        def forcing(time):
            top=.5-3.5*np.exp(-((g.x-.15)/.07)**2) if time<=3600 else np.full(n,2.)
            return dict(water={'bottom':WaterBoundary('head',-.6,.5)},heat={'top':Boundary('temperature',top),'bottom':Boundary('temperature',.5)})
        simulate(f'patch_{n}',s,h,t,7200,120*20/n,forcing,events=(1800,3600,5400),save=True)
    for name,rows in [('scores',scores),('ledger',ledger),('adaptive_trace',trace),('profiles',profiles),('spatial_truncation',spatial),('jacobian',jac),('face_mobility',faces),('patch_metrics',metrics)]:
        if rows:pd.DataFrame(rows).to_csv(out/f'{name}.csv',index=False)
    d=pd.DataFrame(ledger);tr=pd.DataFrame(trace)
    summary=dict(cases=len(scores),complete_cases=sum(x['status']=='complete' for x in scores),stopped_cases=sum(x['status']=='stopped' for x in scores),accepted_substeps=len(d),rejected_trials=int(pd.DataFrame(scores).rejected_trials.sum()),max_local_scaled=float(d.local_scaled.max()),max_local_heat=float(d.local_heat.max()),max_local_water=float(d.local_water.max()),max_cumulative_water_m2=float(d.cumulative_water_residual_m2.abs().max()),max_cumulative_heat_J_m=float(d.cumulative_heat_residual_J_m.abs().max()),profiles=len(profiles))
    assert summary['max_local_scaled']<1.01e-9
    if only_patch is None:
        accepted=tr[tr.accepted];summary.update(max_accepted_ratio=float(accepted.ratio.max()),adaptive_trials=len(tr),adaptive_accepted=len(accepted));assert summary['max_accepted_ratio']<=1 and max(x['max_abs'] for x in jac)<1e-8
    (out/'summary_v0942.json').write_text(json.dumps(summary,indent=2)+'\n');print(summary,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--only-patch',type=int,choices=[60]);args=p.parse_args();run(args.out,args.only_patch)
