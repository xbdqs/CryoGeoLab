"""v0.8.3 flux audits and freezing-column experiments."""
import argparse,json,time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
import pandas as pd
from scipy.integrate import quad
from .monotone1d import KirchhoffColumn,SeriesKirchhoffColumn,SmoothSoil
from .pressure1d import PressureColumn,PressureSoil
from .hydrothermal1d import Boundary
from .hydrothermal_benchmark import budget

def make(s,n,order=12,width=0,impedance=7):
    if s=='series':return SeriesKirchhoffColumn(.3,n,soil=SmoothSoil(freeze_width=width,impedance=impedance),order=order)
    if s=='kirchhoff':return KirchhoffColumn(.3,n,soil=SmoothSoil(freeze_width=width,impedance=impedance),order=order)
    return PressureColumn(.3,n,PressureSoil(impedance=impedance),scheme=s,order=order)
def faces(c,h,t):
    if isinstance(c,SeriesKirchhoffColumn):
        hl=h+c.soil.suction(t);a=hl[:,1]-c.gravity*c.dz/2;b=hl[:,0]+c.gravity*c.dz/2;q1=c.integral(a,b,t[:,0])/c.dz;q2=c.integral(a,b,t[:,1])/c.dz
        return np.divide(2*q1*q2,q1+q2,out=np.zeros_like(q1),where=q1+q2!=0)
    if isinstance(c,KirchhoffColumn):
        hl=h+c.soil.suction(t);return c.integral(hl[:,1]-c.gravity*c.dz/2,hl[:,0]+c.gravity*c.dz/2,t.mean(axis=1))/c.dz
    w,l,i,hl,k,H=c.soil.pressure_state(h,t);a,b=k.T;delta=hl[:,1]-hl[:,0]
    if c.scheme=='harmonic':kh=2*a*b/(a+b)
    elif c.scheme=='geometric':kh=np.sqrt(a*b)
    else:kh=c.mobility(h[:,0],h[:,1],hl[:,0],hl[:,1])
    q=kh*(c.gravity-delta/c.dz)
    if c.scheme=='split_path':
        j=np.flatnonzero(t[:,0]*t[:,1]<0);f=-t[j,0]/(t[j,1]-t[j,0]);mid=h[j,0]+f*(h[j,1]-h[j,0]);k1=c.mobility(h[j,0],mid,hl[j,0],mid);k2=c.mobility(mid,h[j,1],mid,hl[j,1]);q[j]=c.gravity*(f*k1+(1-f)*k2)-(k1*(mid-hl[j,0])+k2*(hl[j,1]-mid))/c.dz
    return q

def audit():
    rng=np.random.default_rng(830);n=4000;h=-np.exp(rng.uniform(np.log(.05),np.log(50),(n,2)));t=rng.uniform(-3,2,(n,2));t[:n//4]=rng.uniform(-3,-.01,(n//4,2));t[n//4:n//2]=rng.uniform(.01,2,(n//4,2));d=1e-5;rows=[]
    for s in ('harmonic','geometric','path','split_path','kirchhoff'):
        for order in ((6,12,24,48) if s in ('path','split_path','kirchhoff') else (12,)):
            c=make(s,160,order);p=h.copy();m=h.copy();p[:,0]+=d;m[:,0]-=d;dl=(faces(c,p,t)-faces(c,m,t))/(2*d);p=h.copy();m=h.copy();p[:,1]+=d;m[:,1]-=d;dr=(faces(c,p,t)-faces(c,m,t))/(2*d);bad=(dl< -1e-12)|(dr>1e-12)
            for label,mask in [('all',np.ones(n,bool)),('frozen',(t<0).all(1)),('warm',(t>=0).all(1)),('crossing',t[:,0]*t[:,1]<0)]:rows.append(dict(scheme=s,order=order,group=label,faces=int(mask.sum()),violations=int((bad&mask).sum()),fraction=float(bad[mask].mean()),min_left_derivative=float(dl[mask].min()),max_right_derivative=float(dr[mask].max())))
    return pd.DataFrame(rows)
def quadrature():
    rng=np.random.default_rng(832);rows=[]
    for j in range(36):
        a,b=rng.uniform(-400,2,2);t=rng.uniform(-3,1)
        if j<12:a,b=rng.uniform(-4,2,2)
        c=make('kirchhoff',160,48);lo,hi=sorted([a,b]);cuts=[x for x in (float(c.soil.suction(t)),0.) if lo<x<hi];ref=quad(lambda p:float(c.conductivity_at(p,t)),lo,hi,points=cuts,epsabs=1e-20,epsrel=1e-10,limit=200)[0]*np.sign(b-a)
        for order in (6,12,24,48):
            val=float(make('kirchhoff',160,order).integral(a,b,t));rows.append(dict(case=j,order=order,a=a,b=b,T=t,reference=ref,integral=val,relative_error=abs(val-ref)/max(abs(ref),1e-30)))
    return pd.DataFrame(rows)
KEYS=['scheme','cells','dt_s','order','width_C','impedance','mode','hours']
def freeze(task):
    s,n,dt,order,width,impedance,mode,hours=task;c=make(s,n,order,width,impedance);soil=c.soil;h=soil.from_water(np.full(n,.25));t=np.full(n,2.);ds=[];elapsed=0;start=time.perf_counter();row=dict(zip(KEYS,task))
    try:
        for j in range(round(hours*3600/dt)):
            if mode=='fixed':h,t,d=c.step(h,t,dt,Boundary(-3),Boundary(2))
            else:h,t,d=c.advance(h,t,dt,Boundary(-3),Boundary(2))
            ds.append(d);elapsed+=dt
    except (RuntimeError,ValueError) as e:return dict(**row,status='failed',message=str(e),elapsed_h=elapsed/3600,seconds=time.perf_counter()-start),[]
    w,l,i,hl,k,H=soil.pressure_state(h,t);row.update(status='ok',message='',elapsed_h=elapsed/3600,seconds=time.perf_counter()-start,upper_water_change_mm=float((w[:n//2]-.25).sum()*c.dz*1000),max_water=float(w.max()),peak_depth_m=float(c.z[np.argmax(w)]),max_ice=float(i.max()),rejected_steps=sum(x['rejected_steps'] for x in ds),backtracks=sum(x['backtracks'] for x in ds),min_dt_s=min(x['min_dt_s'] for x in ds),**budget(ds))
    return row,[dict(**{k:row[k] for k in KEYS},depth_m=z,total_water=ww,temperature_C=tt,ice_equiv=ii,liquid_water=ll,pressure_head_m=hh) for z,ww,tt,ii,ll,hh in zip(c.z,w,t,i,l,h)]
def main(out,workers,extended=False):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);audit().to_csv(out/'flux_monotonicity.csv',index=False);quadrature().to_csv(out/'quadrature.csv',index=False)
    tasks=[(s,n,450,12,0,7,'adaptive',48) for s in ('kirchhoff','split_path') for n in (40,80,160,320)]
    tasks += [(s,160,dt,12,0,7,'fixed',48) for s in ('kirchhoff','split_path') for dt in (450,225)]
    tasks += [('kirchhoff',160,450,o,0,7,'adaptive',48) for o in (6,24)]
    tasks += [('kirchhoff',160,450,12,w,7,'adaptive',48) for w in (.02,.1)]
    tasks += [('kirchhoff',160,450,12,0,i,'adaptive',48) for i in (0,3,12)]
    if extended:tasks += [('kirchhoff',640,450,12,0,7,'adaptive',48),('kirchhoff',320,225,12,0,7,'adaptive',48),('split_path',320,450,24,0,7,'adaptive',48)]
    rows=[];profiles=[]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for f in as_completed([ex.submit(freeze,t) for t in tasks]):
            r,p=f.result();rows.append(r);profiles.extend(p);print({k:r.get(k) for k in KEYS+['status','upper_water_change_mm','seconds','message']},flush=True);pd.DataFrame(rows).sort_values(KEYS).to_csv(out/'freeze_scores.csv',index=False)
            if profiles:pd.DataFrame(profiles).sort_values(KEYS+['depth_m']).to_csv(out/'freeze_profiles.csv',index=False)
    r=pd.DataFrame(rows);p=pd.DataFrame(profiles);comp=[]
    for s in ('kirchhoff','split_path'):
        sub=p[(p.scheme==s)&(p.dt_s==450)&(p.order==12)&(p.width_C==0)&(p.impedance==7)&(p['mode']=='adaptive')]
        for n in (40,80,160,320):
            x=sub[sub.cells==n].sort_values('depth_m');y=sub[sub.cells==2*n].sort_values('depth_m')
            if len(x)!=n or len(y)!=2*n:continue
            record=dict(scheme=s,coarse=n,fine=2*n)
            for var in ('total_water','temperature_C','ice_equiv'):
                d=y[var].to_numpy().reshape(n,2).mean(1)-x[var].to_numpy();record[var+'_rmse']=float(np.sqrt(np.mean(d*d)));record[var+'_max_abs']=float(abs(d).max())
            comp.append(record)
    pd.DataFrame(comp).to_csv(out/'profile_refinement.csv',index=False)
    g=r[r.status=='ok'];summary=dict(version='0.8.3',cases=len(r),success=len(g),failed=len(r)-len(g),audit_faces=4000,quadrature_cases=36,max_water_residual_m=float(g.water_residual_m.abs().max()),max_relative_energy_residual=float(g.relative_energy_residual.max()))
    (out/'summary_v083.json').write_text(json.dumps(summary,indent=2));print(summary,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--workers',type=int,default=4);p.add_argument('--extended',action='store_true');a=p.parse_args();main(a.out,a.workers,a.extended)
