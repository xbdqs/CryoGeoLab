"""Local reference and manufactured solution benchmarks for v0.8.4."""
import argparse,json,zipfile,hashlib,warnings
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.linalg import svdvals
from numpy.polynomial.legendre import leggauss
from .reference_flux import direct_collocation_flux,isothermal_flux
from .monotone1d import SmoothSoil,KirchhoffColumn
from .monotone_benchmark import make,faces
from .hydrothermal1d import Boundary,RHO,LF,CW,BETA

def load_profiles(path):
    if str(path).endswith('.zip'):
        with zipfile.ZipFile(path) as z:
            with z.open('freeze_profiles.csv') as f:return pd.read_csv(f)
    return pd.read_csv(path)

def archived(p,n,scheme):
    x=p[(p.scheme==scheme)&(p.cells==n)&(p.dt_s==450)&(p.order==12)&(p.width_C==0)&(p.impedance==7)&(p['mode']=='adaptive')].sort_values('depth_m')
    if len(x)!=n:raise ValueError(f'expected {n} cells for {scheme}, got {len(x)}')
    return x

def local_cases(p):
    cases=[];s=SmoothSoil()
    for j,(a,b,t0,t1) in enumerate([(-5,-2,-.03,-.03),(-2,-5,1,1),(-20,-2,-.1,1),(-250,-100,-2,-.8),(-10,-2,-.05,-.01),(-4,-1,-.01,.01),(-2,-1,.1,.2),(-250,-240,-2,-1.95),(-250,-245,-2,-1.95),(-5,-2,-.01,-.01),(-.8,-.2,.1,.1),(-100,-120,-.8,-.9)]):
        cases.append((f'controlled_{j:02d}','controlled',a-float(s.suction(t0)),b-float(s.suction(t1)),t0,t1,.003,0.))
    for name in ('split_path','kirchhoff'):
        x=archived(p,320,name);h=x.pressure_head_m.to_numpy();t=x.temperature_C.to_numpy();w=x.total_water.to_numpy()
        ix=sorted(set([0,1,5,10,20,40,80,120,160,240,318,int(np.clip(np.argmax(w),0,318)),int(np.clip(np.argmin(abs(t)),0,318))]))
        for j in ix:cases.append((f'{name}_{j}',name,h[j],h[j+1],t[j],t[j+1],.3/320,1.))
    return cases

def reference_one(case):
    name,group,h0,h1,t0,t1,dz,g=case;s=SmoothSoil();p0,p1=np.array([h0,h1])+s.suction([t0,t1]);row=dict(case=name,group=group,h0=h0,h1=h1,t0=t0,t1=t1,dz=dz,gravity=g,liquid_head_left=p0,liquid_head_right=p1)
    schemes=('harmonic','geometric','split_path','kirchhoff','series')
    for scheme in schemes:
        c=make(scheme,2,24);c.dz=dz;c.gravity=g
        row[scheme]=float(faces(c,np.array([[h0,h1]]),np.array([[t0,t1]]))[0])
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore',RuntimeWarning)
            q1,m1,r1=direct_collocation_flux(s,p0,p1,t0,t1,dz,g,tol=1e-6)
            q2,m2,r2=direct_collocation_flux(s,p0,p1,t0,t1,dz,g,tol=1e-8)
        err=abs(q2-q1)/max(abs(q2),1e-30);miderr=abs(m2-m1)
        row.update(reference=q2,interface_head=m2,relative_tolerance_difference=err,interface_difference_m=miderr,collocation_residual=r2,status='ok' if err<1e-3 and miderr<1e-3 else 'unverified',message='')
        if t0==t1 and g==0:row['analytic_relative_error']=abs(q2-isothermal_flux(s,p0,p1,t0,dz))/max(abs(q2),1e-30)
        if row['status']=='ok':
            for scheme in schemes:row[scheme+'_relative_error']=abs(row[scheme]-q2)/max(abs(q2),1e-30)
    except (RuntimeError,ValueError,FloatingPointError,OverflowError) as e:row.update(status='failed',message=str(e))
    return row

def retention_derivative(s,h):
    u=np.maximum(-np.asarray(h),0);return (s.saturated-s.residual)*s.m*s.n*s.alpha**s.n*u**(s.n-1)*(1+(s.alpha*u)**s.n)**(-s.m-1)+s.specific_storage*(np.asarray(h)>0)

def manufactured(s,z,time,regime):
    z=np.asarray(z);k=2*np.pi/.3;omega=2*np.pi/7200.;phase=omega*time
    h=-1.2+.12*np.sin(k*z)*np.cos(phase);hz=.12*k*np.cos(k*z)*np.cos(phase);ht=-.12*omega*np.sin(k*z)*np.sin(phase)
    T=(-.055 if regime=='frozen' else .5)+.012*np.cos(k*z)*np.sin(phase+.3);Tz=-.012*k*np.sin(k*z)*np.sin(phase+.3);Tt=.012*omega*np.cos(k*z)*np.cos(phase+.3)
    w,l,ice,hl,K,H=s.pressure_state(h,T);bz=BETA if regime=='frozen' else 0.
    q=K*(1-hz-bz*Tz);f=-s.conductivity*Tz+RHO*q*(LF+CW*T)
    wt=retention_derivative(s,h)*ht;Ht=s.capacity*Tt+RHO*LF*retention_derivative(s,hl)*(ht+bz*Tt)
    return h,T,q,f,wt,Ht

class ManufacturedColumn(KirchhoffColumn):
    def set_forcing(self,time,regime):
        e=np.linspace(0,.3,self.n+1);_,_,q,f,_,_=manufactured(self.soil,e,time,regime)
        x,w=leggauss(8);z=self.z[:,None]+self.dz*x/2;_,_,_,_,wt,Ht=manufactured(self.soil,z,time,regime)
        sw=wt@w/2+np.diff(q)/self.dz;se=Ht@w/2+np.diff(f)/self.dz
        self.exact_boundary=(q[[0,-1]],f[[0,-1]]);self.source_q=np.r_[0,np.cumsum(sw)*self.dz];self.source_f=np.r_[0,np.cumsum(se)*self.dz]
    def fluxes(self,h,t,top,bottom):
        q,f,w,H=super().fluxes(h,t,top,bottom);q[[0,-1]],f[[0,-1]]=self.exact_boundary
        return q-self.source_q,f-self.source_f,w,H

def mms(regime,n,dt):
    s=SmoothSoil();c=ManufacturedColumn(.3,n,soil=s,order=24);h,T,*_=manufactured(s,c.z,0,regime);end=1800.;maxr=0.
    for j in range(round(end/dt)):
        c.set_forcing((j+1)*dt,regime);h,T,d=c.step(h,T,dt,Boundary(),Boundary(),tol=1e-10);maxr=max(maxr,d['max_residual'])
    he,Te,*_=manufactured(s,c.z,end,regime);w,l,i,*_=s.pressure_state(h,T);we,le,ie,*_=s.pressure_state(he,Te)
    row=dict(regime=regime,cells=n,dt_s=dt,max_scaled_residual=maxr)
    for key,a,b in [('head',h,he),('temperature',T,Te),('water',w,we),('ice',i,ie)]:row[key+'_rmse']=float(np.sqrt(np.mean((a-b)**2)))
    prof=pd.DataFrame(dict(regime=regime,cells=n,dt_s=dt,z=c.z,h=h,h_exact=he,T=T,T_exact=Te,w=w,w_exact=we,ice=i,ice_exact=ie))
    return row,prof

def condition(p):
    rows=[];detail=[];s=SmoothSoil()
    for name in ('split_path','kirchhoff'):
        for n in (80,160,320):
            x=archived(p,n,name);h=x.pressure_head_m.to_numpy();t=x.temperature_C.to_numpy();w=x.total_water.to_numpy();z=x.depth_m.to_numpy();hl=h+s.suction(t)
            dw=retention_derivative(s,h);dl=retention_derivative(s,hl);ratio=dl/dw
            d=1e-5;kp=s.pressure_state(h+d,t)[4];km=s.pressure_state(h-d,t)[4];dln=(np.log(kp)-np.log(km))/(2*d);grad=np.gradient(hl,z);pe=abs(dln*(1-grad)*(.3/n))
            c=make(name,n,12);top=Boundary(-3);bottom=Boundary(2);dt=450.;fac=dt/c.dz;X=np.column_stack((np.arcsinh(h),t)).ravel();q0,f0,w0,H0=c.fluxes(h,t,top,bottom)
            def residual(X):
                q,f,ww,H=c.fluxes(np.sinh(X[::2]),X[1::2],top,bottom);return np.column_stack(((ww-w0-fac*(q[:-1]-q[1:]))/.1,(H-H0-fac*(f[:-1]-f[1:]))/s.capacity)).ravel()
            J=np.zeros((2*n,2*n));eps=2e-6
            for v in (0,1):
                for color in range(3):
                    ids=2*np.arange(color,n,3)+v;Xp=X.copy();Xm=X.copy();Xp[ids]+=eps;Xm[ids]-=eps;dr=(residual(Xp)-residual(Xm))/(2*eps)
                    for j in ids:
                        rr=np.arange(max(0,2*(j//2-1)),min(2*n,2*(j//2+2)));J[rr,j]=dr[rr]
            vals=svdvals(J);cold=t<-.5
            rows.append(dict(scheme=name,cells=n,cold_cells=int(cold.sum()),cold_liquid_to_total_sensitivity_median=float(np.median(ratio[cold])),cold_liquid_to_total_sensitivity_min=float(ratio[cold].min()),cell_pe_max=float(pe.max()),cells_pe_gt2=int((pe>2).sum()),condition_2=float(vals[0]/vals[-1]),smallest_singular_value=float(vals[-1]),largest_singular_value=float(vals[0])))
            detail.append(pd.DataFrame(dict(scheme=name,cells=n,z=z,h=h,T=t,water=w,liquid_to_total_sensitivity=ratio,cell_pe_proxy=pe)))
    return pd.DataFrame(rows),pd.concat(detail,ignore_index=True)

def main(archive,out,workers):
    from concurrent.futures import ProcessPoolExecutor
    out=Path(out);out.mkdir(parents=True,exist_ok=True);p=load_profiles(archive)
    with ProcessPoolExecutor(max_workers=workers) as ex: rows=list(ex.map(reference_one,local_cases(p)))
    r=pd.DataFrame(rows);r.to_csv(out/'local_flux_reference.csv',index=False);print('Local reference statuses',r.groupby(['group','status']).size(),flush=True)
    rr=[];pp=[]
    for regime in ('warm','frozen'):
        for n,dt in [(20,120),(40,60),(80,30),(40,120),(40,30)]:
            a,b=mms(regime,n,dt);rr.append(a);pp.append(b);print('MMS',a,flush=True)
    m=pd.DataFrame(rr);m.to_csv(out/'manufactured_scores.csv',index=False);pd.concat(pp).to_csv(out/'manufactured_profiles.csv',index=False)
    d,x=condition(p);d.to_csv(out/'condition_summary.csv',index=False);x.to_csv(out/'condition_profiles.csv',index=False);print(d.to_string(index=False),flush=True)
    ok=r[r.status=='ok'];summary=dict(version='0.8.4',archive_sha256=hashlib.sha256(Path(archive).read_bytes()).hexdigest(),local_cases=len(r),local_verified=len(ok),local_failed=int((r.status=='failed').sum()),local_unverified=int((r.status=='unverified').sum()),mms_cases=len(m),jacobians=len(d))
    if str(archive).endswith('.zip'):
        with zipfile.ZipFile(archive) as z: profile_bytes=z.read('freeze_profiles.csv')
    else: profile_bytes=Path(archive).read_bytes()
    summary['profile_csv_sha256']=hashlib.sha256(profile_bytes).hexdigest()
    (out/'summary_v084.json').write_text(json.dumps(summary,indent=2));print(summary,flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--archive',required=True);a.add_argument('--out',required=True);a.add_argument('--workers',type=int,default=4);v=a.parse_args();main(v.archive,v.out,v.workers)
