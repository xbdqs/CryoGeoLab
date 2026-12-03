"""Early-freeze comparison; controlled numerical scenarios, not observations."""
import argparse,json,time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
import pandas as pd
from .adaptive1d import ErrorControl,integrate,front_depth
from .monotone_benchmark import make
from .hydrothermal1d import Boundary

def run(task):
    label,n,mode,level,end=task;c=make('split_path',n,24);h=c.soil.from_water(np.full(n,.25));t=np.full(n,2.);b=(Boundary(-3),Boundary(2));start=time.perf_counter();check=[x for x in (300.,900.,1800.,3600.,7200.) if x<=end];ctl=ErrorControl(water=.001*level,ice=.001*level,temperature=.02*level,front=.001*level);tr=[];bud=[];p=[];elapsed=0.;status=dict(status='ok',message='',elapsed_s=0.)
    if mode=='adaptive':status,p,tr,bud=integrate(c,h,t,end,lambda _:b,ctl,initial_dt=30.,checkpoints=check)
    else:
        try:
            for stop in sorted(set(check+[end])):
                while elapsed<stop-1e-9:
                    dt=min(level,stop-elapsed);h,t,d=c.step(h,t,dt,*b,tol=1e-8);bud.append(d);elapsed+=dt;tr.append(dict(time_start_s=elapsed-dt,dt_s=dt,time_end_s=elapsed,accepted=True,reason='fixed',max_residual=d['max_residual']))
                p.append((elapsed,h.copy(),t.copy()))
        except RuntimeError as e:status.update(status='failed',message=str(e))
        status['elapsed_s']=elapsed
    key=dict(case=label,cells=n,mode=mode,level=level,end_s=end);prof=[];snap=[]
    for ti,h,t in p:
        w,l,i,*_=c.soil.pressure_state(h,t);f=front_depth(c.z,t,.3,-3,2);snap.append(dict(**key,time_s=ti,upper_gain_mm=float(np.sum(w[:n//2]-.25)*c.dz*1000),max_water=float(w.max()),peak_depth_m=float(c.z[w.argmax()]),front_m=f));prof.extend(dict(**key,time_s=ti,z=z,h=hh,T=tt,w=ww,ice=ii,liquid=ll) for z,hh,tt,ww,ii,ll in zip(c.z,h,t,w,i,l))
    sums={k:sum(d[k] for d in bud) for k in ('water_change_m','water_boundary_m','energy_change_J_m2','energy_boundary_J_m2')};row=dict(**key,**status,seconds=time.perf_counter()-start,accepted=sum(r['accepted'] for r in tr),rejected=sum(not r['accepted'] for r in tr),nonlinear_rejected=sum(r['reason']=='nonlinear_failure' for r in tr),min_accepted_dt=min((r['dt_s'] for r in tr if r['accepted']),default=np.nan),max_residual=max((d['max_residual'] for d in bud),default=np.nan),water_residual_m=sums['water_change_m']-sums['water_boundary_m'],energy_residual_J_m2=sums['energy_change_J_m2']-sums['energy_boundary_J_m2'],relative_energy_residual=abs(sums['energy_change_J_m2']-sums['energy_boundary_J_m2'])/max(abs(sums['energy_boundary_J_m2']),1.))
    return row,[dict(**key,**r) for r in tr],prof,snap

def compare(p):
    rows=[]
    for a,b in [('adaptive80','adaptive160'),('adaptive160','adaptive320'),('adaptive320','adaptive640'),('adaptive80','tight80'),('tight80','reference80'),('fixed80','reference80'),('adaptive80','reference80')]:
        for ti in sorted(p.time_s.unique()):
            x=p[(p.case==a)&(p.time_s==ti)].sort_values('z');y=p[(p.case==b)&(p.time_s==ti)].sort_values('z');n=len(x);m=len(y)
            if not n or not m or m%n:continue
            row=dict(coarse=a,fine=b,time_s=ti,coarse_cells=n,fine_cells=m)
            for k in ('w','ice','T'):
                d=y[k].to_numpy().reshape(n,m//n).mean(1)-x[k].to_numpy();row[k+'_rmse']=float(np.sqrt(np.mean(d*d)));row[k+'_max_abs']=float(abs(d).max())
            rows.append(row)
    return pd.DataFrame(rows)

def main(out,workers=4,extended=False):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    tasks=[(f'adaptive{n}',n,'adaptive',1.,1800.) for n in (80,160,320)]+[('tight80',80,'adaptive',.25,1800.),('reference80',80,'fixed',5.,1800.),('fixed80',80,'fixed',450.,1800.)]
    if extended:tasks += [('adaptive640',640,'adaptive',1.,1800.)]
    rows=[];tr=[];p=[];s=[]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for f in as_completed([ex.submit(run,t) for t in tasks]):
            a,b,c,d=f.result();rows.append(a);tr.extend(b);p.extend(c);s.extend(d);print(a,flush=True)
            for name,data,keys in [('adaptive_scores',rows,['case']),('attempt_trace',tr,['case','time_start_s']),('adaptive_profiles',p,['case','time_s','z']),('snapshots',s,['case','time_s'])]:
                if data:pd.DataFrame(data).sort_values(keys,kind='stable').to_csv(out/(name+'.csv'),index=False)
    p=pd.DataFrame(p);compare(p).to_csv(out/'profile_comparison.csv',index=False);(out/'summary_v085.json').write_text(json.dumps(dict(version='0.8.5',cases=len(rows),success=sum(r['status']=='ok' for r in rows),profiles=len(p),extended=extended),indent=2))
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--out',required=True);a.add_argument('--workers',type=int,default=4);a.add_argument('--extended',action='store_true');v=a.parse_args();main(v.out,v.workers,v.extended)
