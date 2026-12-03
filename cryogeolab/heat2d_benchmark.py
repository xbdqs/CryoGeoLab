"""Reproducible thermal-only benchmarks; synthetic parameters, not MRI calibration."""
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
from .heat2d import Grid2D, EnthalpyField, Heat2D, Boundary, SIDES
from .heat1d import HeatColumn, PhaseLaw

D = lambda v: Boundary('temperature',v)
F = lambda v: Boundary('flux',v)


def run(out):
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    scores=[]; ledgers=[]; profiles=[]; configs=[]
    def simulate(name,g,law,kx,kz,initial,end,dt,bc,src=lambda t:0.,exact=None,keep=None,group='',meta=None):
        solver=Heat2D(g,law,kx,kz); t=initial.copy(); x,z=g.mesh; v=g.volume
        initial_energy=float(law.enthalpy(t).sum()*v)
        net=absinput=0.; maxlocal=0.; maxres=0.; maxit=0
        configs.append(dict(case=name,group=group,nx=g.nx,nz=g.nz,width_m=g.width,height_m=g.height,dt_s=dt,end_s=end,**(meta or {})))
        def save(time):
            truth=np.full(g.shape,np.nan) if exact is None else exact(time)
            for j,i in np.ndindex(g.shape):
                profiles.append(dict(case=name,time_s=time,ix=i,iz=j,x_m=x[j,i],z_m=z[j,i],temperature_C=t[j,i],exact_C=truth[j,i],liquid_fraction=frac[j,i],enthalpy_J_m3=h[j,i],capacity_J_m3K=law.capacity[j,i],latent_J_m3=law.latent[j,i],solidus_C=law.solidus[j,i],liquidus_C=law.liquidus[j,i],kx_W_mK=solver.kx[j,i],kz_W_mK=solver.kz[j,i]))
        frac=law.fraction(t); h=law.enthalpy(t); save(0.)
        n=int(round(end/dt)); assert np.isclose(n*dt,end)
        wanted=set([n]) if keep is None else set(keep)|{n}
        for step in range(1,n+1):
            time=step*dt
            t,info=solver.step(t,dt,bc(time),src(time))
            net+=sum(info[f'heat_{s}'] for s in SIDES)+info['source_heat']
            absinput+=sum(abs(info[f'heat_{s}']) for s in SIDES)+abs(info['source_heat'])
            energy=float(law.enthalpy(t).sum()*v)
            maxlocal=max(maxlocal,info['max_cell_residual']);maxres=max(maxres,abs(info['residual']));maxit=max(maxit,info['iterations'])
            ledgers.append(dict(case=name,step=step,time_s=time,dt_s=dt,energy_J_m=energy,initial_energy_J_m=initial_energy,cumulative_input_J_m=net,cumulative_abs_input_J_m=absinput,**info))
            if step in wanted:
                frac=law.fraction(t); h=law.enthalpy(t); save(time)
        err=None if exact is None else t-exact(end)
        score=dict(case=name,group=group,nx=g.nx,nz=g.nz,dt_s=dt,end_s=end,steps=n,
                   rmse_C=np.nan if err is None else float(np.sqrt(np.mean(err**2))),
                   max_error_C=np.nan if err is None else float(np.max(np.abs(err))),
                   min_C=float(t.min()),max_C=float(t.max()),mean_liquid_fraction=float(law.fraction(t).mean()),
                   energy_residual_J_m=energy-initial_energy-net,relative_energy_residual=abs(energy-initial_energy-net)/max(1.,absinput),
                   max_step_residual_J_m=maxres,max_cell_residual_J_m3=maxlocal,max_newton_iterations=maxit)
        scores.append(score); print(name, 'RMSE', score['rmse_C'], 'budget',score['relative_energy_residual'],flush=True)
        return t
    # Mixed boundary, exact affine field with non-zero flux on both z edges.
    g=Grid2D(1.,.6,16,12); x,z=g.mesh; linear=lambda t: 1.+2*x-3*z
    simulate('affine_mixed',g,EnthalpyField(g),1.5,2.,linear(0),3600,600,
             lambda t:dict(left=D(1.-3*g.z),right=D(3.-3*g.z),bottom=F(6.),top=F(-6.)),exact=linear,group='steady')
    # Layer interface at x=0.5, exact series-resistance solution, discontinuous k.
    g=Grid2D(1.,.6,24,16); x,z=g.mesh;k=np.where(x<.5,.5,2.)
    exact=lambda t: 2.-(2./(0.5/.5+0.5/2.))*np.where(x<.5,x/.5,.5/.5+(x-.5)/2.)
    simulate('layer_series',g,EnthalpyField(g),k,k,exact(0),3600,600,lambda t:dict(left=D(2.),right=D(0.)),exact=exact,group='steady')
    # Anisotropic insulated exact cosine mode. dt decreases by h^2.
    C=2e6; kx=1.5;kz=.7;end=24000.
    for n in (12,24,48):
        g=Grid2D(1.,.6,n,n);x,z=g.mesh;lam=(kx*(np.pi/g.width)**2+kz*(np.pi/g.height)**2)/C
        exact=lambda t: 2.+np.cos(np.pi*x/g.width)*np.cos(np.pi*z/g.height)*np.exp(-lam*t)
        simulate(f'cosine_{n}',g,EnthalpyField(g,C),kx,kz,exact(0),end,1500/(n/12)**2,lambda t:{},exact=exact,group='space_time')
    # Temporal convergence against the exact semi-discrete FV cosine eigenmode.
    g=Grid2D(1.,.6,24,24);x,z=g.mesh
    lam=(4*kx*np.sin(np.pi/(2*g.nx))**2/g.dx**2+4*kz*np.sin(np.pi/(2*g.nz))**2/g.dz**2)/C
    exact=lambda t: 2.+np.cos(np.pi*x/g.width)*np.cos(np.pi*z/g.height)*np.exp(-lam*t)
    for dt in (3000,1500,750,375):
        simulate(f'time_{dt}',g,EnthalpyField(g,C),kx,kz,exact(0),end,dt,lambda t:{},exact=exact,group='time')
    # Nonlinear manufactured solution, exact continuum source (not discrete residual).
    C=2e6; L=6e7; end=24000.;tau=20000.; k=1.4
    for n in (12,24,48):
        g=Grid2D(1.,.6,n,n); x,z=g.mesh; law=EnthalpyField(g,C,L)
        mode=np.cos(np.pi*x/g.width)*np.cos(np.pi*z/g.height)
        exact=lambda t: -.5+.35*mode*np.exp(-t/tau)
        def src(t):
            u=exact(t)+.5; temp=exact(t); cap=C+L*6*(temp+1)*(-temp)
            return -cap*u/tau + k*((np.pi/g.width)**2+(np.pi/g.height)**2)*u
        simulate(f'phase_mms_{n}',g,law,k,k,exact(0),end,1500/(n/12)**2,lambda t:{},src,exact=exact,group='phase_mms')
    # Match existing 1-D HeatColumn under horizontally invariant conditions.
    g=Grid2D(.3,.1,8,40); x,z=g.mesh;law=EnthalpyField(g,2e6,6e7); c=HeatColumn(.1,40,1.2,PhaseLaw(2e6,6e7))
    ref=np.full(40,.5)
    for _ in range(120): ref=c.step(ref,60,.5,-3.)[0]
    simulate('reduction_1d',g,law,1.2,1.2,np.full(g.shape,.5),7200,60,lambda t:dict(bottom=D(.5),top=D(-3.)),exact=lambda t:np.broadcast_to(ref[:,None],g.shape) if t==7200 else np.full(g.shape,np.nan),group='reduction')
    # Insulated uniform phase crossing with exact energy input; no spatial gradients.
    g=Grid2D(.3,.2,12,8);law=EnthalpyField(g,2e6,6e7);start=-1.5;target=.5;end=3600.;q=(float(law.enthalpy(target)[0,0])-float(law.enthalpy(start)[0,0]))/end
    simulate('uniform_phase_source',g,law,1.2,1.2,np.full(g.shape,start),end,60,lambda t:{},lambda t:q,
             exact=lambda t:np.full(g.shape,start if t==0 else target),group='phase_energy')
    # Real 2-D lateral gradients: a cold surface patch and a low conductivity inclusion.
    # Boundary jumps at 6 h, fixed inventory, heterogeneous capacity and latent heat.
    for n in (24,48):
        g=Grid2D(.6,.4,n,2*n//3);x,z=g.mesh
        inclusion=(x>=.2)&(x<.4)&(z>=.15)&(z<.3)
        k=np.where(inclusion,.55,1.6); law=EnthalpyField(g,np.where(inclusion,1.6e6,2e6),np.where(inclusion,3e7,6e7))
        dt=300*(24/n)**2;end=43200.; switch=21600.
        def bc(t):
            top=np.where((g.x>=.1)&(g.x<.5),-5.,1.) if t<=switch else np.full(g.nx,3.)
            return dict(top=D(top),bottom=D(1.))
        simulate(f'patch_{n}',g,law,k,k,np.full(g.shape,1.),end,dt,bc,keep=[int(switch/dt),int(32400/dt)],group='patch')
    for filename,rows in [('scores',scores),('ledger',ledgers),('profiles',profiles),('config',configs)]: pd.DataFrame(rows).to_csv(out/f'{filename}.csv',index=False)
    # Order computed from three independent refinement levels; no assumed order.
    sdf=pd.DataFrame(scores); conv=[]
    for group in ('space_time','time','phase_mms'):
        a=sdf[sdf.group==group].reset_index(drop=True)
        for i in range(1,len(a)):
            r0,r1=a.iloc[i-1],a.iloc[i]; ratio=r0.dt_s/r1.dt_s if group=='time' else r1.nx/r0.nx
            conv.append(dict(group=group,coarse=r0['case'],fine=r1['case'],error_coarse_C=r0.rmse_C,error_fine_C=r1.rmse_C,observed_order=np.log(r0.rmse_C/r1.rmse_C)/np.log(ratio)))
    pd.DataFrame(conv).to_csv(out/'convergence.csv',index=False)


def main():
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);run(p.parse_args().out)

if __name__=='__main__': main()
