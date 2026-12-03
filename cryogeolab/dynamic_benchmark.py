"""Dynamic thermal ablation, warm analytical limit, D007 shape check."""
import argparse,hashlib,json,time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
from dataclasses import replace
import numpy as np
import pandas as pd
from .dynamic1d import DynamicSoil,DynamicColumn
from .adaptive1d import integrate,ErrorControl,front_depth
from .hydrothermal1d import Boundary
from .transport_benchmark import thermal
from .run import get_dir
MODES={'constant':(False,False,True,'geometric'),'k_only':(True,False,True,'geometric'),'c_only':(False,True,True,'geometric'),'dynamic':(True,True,True,'geometric'),'equal_volume':(True,True,False,'geometric'),'parallel':(True,True,True,'parallel'),'series':(True,True,True,'series')}
def setup(mode):
    dk,dc,den,mix=MODES[mode];s=DynamicSoil(mixing=mix,dynamic_k=dk,dynamic_c=dc,density_aware=den)
    _,k,c=DynamicSoil().thermal_state(.25,.25)
    return replace(s,conductivity=float(k),capacity=float(c))
def trial(task):
    mode,n,end=task;s=setup(mode);c=DynamicColumn(.3,n,s,scheme='split_path',order=24);h=s.from_water(np.full(n,.25));t=np.full(n,2.);b=(Boundary(-3),Boundary(2));start=time.perf_counter()
    status,p,tr,bud=integrate(c,h,t,end,lambda _:b,ErrorControl(),initial_dt=30.,checkpoints=(300,900,1800))
    key=dict(mode=mode,cells=n,end_s=end);prof=[]
    for ti,h,t in p:
        w,l,i,_,_,H=s.pressure_state(h,t);f,k,cap=s.thermal_state(w,l);kused=k if s.dynamic_k else np.full(n,s.conductivity);cused=cap if s.dynamic_c else np.full(n,s.capacity)
        prof.extend(dict(**key,time_s=ti,z_m=z,T_C=tt,head_m=hh,w=ww,liquid=ll,ice_equiv=ii,ice_volume=ff[2],air=ff[3],k_W_mK=kk,C_J_m3K=cc,H_J_m3=ee) for z,tt,hh,ww,ll,ii,ff,kk,cc,ee in zip(c.z,t,h,w,l,i,f,kused,cused,H))
    sums={k:sum(d[k] for d in bud) for k in ('water_change_m','water_boundary_m','energy_change_J_m2','energy_boundary_J_m2')};row=dict(**key,**status,seconds=time.perf_counter()-start,accepted=sum(r['accepted'] for r in tr),rejected=sum(not r['accepted'] for r in tr),water_residual_m=sums['water_change_m']-sums['water_boundary_m'],energy_residual_J_m2=sums['energy_change_J_m2']-sums['energy_boundary_J_m2'],energy_boundary_J_m2=sums['energy_boundary_J_m2'],relative_energy_residual=abs(sums['energy_change_J_m2']-sums['energy_boundary_J_m2'])/max(abs(sums['energy_boundary_J_m2']),1),warm_control_k=s.conductivity,warm_control_c=s.capacity)
    if p:
        ti,h,t=p[-1];w,l,i,*_=s.pressure_state(h,t);f,k,cap=s.thermal_state(w,l);row.update(last_snapshot_s=ti,front_m=front_depth(c.z,t,.3,-3,2),max_water=float(w.max()),ice_mm=float(i.sum()*c.dz*1000),upper_gain_mm=float((w[:n//2]-.25).sum()*c.dz*1000),min_air=float(f[:,3].min()),k_min=float(k.min() if s.dynamic_k else s.conductivity),k_max=float(k.max() if s.dynamic_k else s.conductivity),c_min=float(cap.min() if s.dynamic_c else s.capacity),c_max=float(cap.max() if s.dynamic_c else s.capacity))
    return row,prof,[dict(**key,**r) for r in tr]
def analytic():
    rows=[];s=setup('dynamic');_,k,C=s.thermal_state(.25,.25);alpha=float(k/C)
    for n,dt in [(20,30),(40,15),(80,7.5)]:
        length=.3;c=DynamicColumn(length,n,s,gravity=False);h=s.from_water(np.full(n,.25));t=2+np.sin(np.pi*c.z/length);bc=(Boundary(2),Boundary(2));end=600;energy=0;water=0
        for _ in range(round(end/dt)):
            h,t,d=c.step(h,t,dt,*bc,tol=1e-8);energy+=d['energy_change_J_m2']-d['energy_boundary_J_m2'];water+=d['water_change_m']-d['water_boundary_m']
        exact=2+np.sin(np.pi*c.z/length)*np.exp(-alpha*(np.pi/length)**2*end)
        rows.append(dict(cells=n,dt_s=dt,temperature_rmse=float(np.sqrt(np.mean((t-exact)**2))),water_max_error=float(abs(s.storage(h)-.25).max()),energy_residual_J_m2=energy,water_residual_m=water))
    return pd.DataFrame(rows)
def data_check(raw,out):
    d,s=thermal(Path(raw),out);source=get_dir(Path(raw),7)/'mh76cs6krn-1.zip';rows=[]
    for mix in ['geometric','parallel','series']:
        soil=DynamicSoil(mixing=mix)
        for w0 in [.15,.25,.35]:
            tt=np.array(sorted(s.T_C.unique()));h=np.full(len(tt),soil.from_water(w0));w,l,*_=soil.pressure_state(h,tt);_,k,c=soil.thermal_state(w,l)
            for prop,pred in [('thermal conductivity',k),('heat capacity',c)]:
                obs=s[s.property==prop].set_index('T_C').loc[tt,'mean'].to_numpy();warm=tt==20;pr=pred/pred[warm][0];ob=obs/obs[warm][0]
                for T,a,b in zip(tt,ob,pr):rows.append(dict(mixing=mix,assumed_water=w0,property=prop,T_C=T,observed_ratio=a,predicted_ratio=b,error=b-a))
    p=pd.DataFrame(rows);p.to_csv(out/'d007_shape_comparison.csv',index=False);g=p[p.T_C<0].groupby(['mixing','assumed_water','property']).error.agg(rmse=lambda a:np.sqrt(np.mean(a*a))).reset_index();g.to_csv(out/'d007_shape_scores.csv',index=False)
    return len(d),hashlib.sha256(source.read_bytes()).hexdigest()
def main(raw,out,workers=4):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);nobs,sha=data_check(raw,out);a=analytic();a.to_csv(out/'warm_analytic.csv',index=False);print(a.to_string(index=False),flush=True)
    tasks=[(m,80,1800.) for m in MODES]+[(m,160,1800.) for m in ('constant','dynamic')];rows=[];p=[];tr=[]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for f in as_completed([ex.submit(trial,t) for t in tasks]):
            r,x,y=f.result();rows.append(r);p.extend(x);tr.extend(y);print(r,flush=True)
            pd.DataFrame(rows).sort_values(['cells','mode']).to_csv(out/'dynamic_scores.csv',index=False)
            if p:pd.DataFrame(p).sort_values(['cells','mode','time_s','z_m']).to_csv(out/'dynamic_profiles.csv',index=False)
            if tr:pd.DataFrame(tr).sort_values(['cells','mode','time_start_s'],kind='stable').to_csv(out/'dynamic_trace.csv',index=False)
    r=pd.DataFrame(rows);q=pd.DataFrame(p);ref=[]
    for mode in ('constant','dynamic'):
        x=q[(q['mode']==mode)&(q.cells==80)&(q.time_s==1800)].sort_values('z_m');y=q[(q['mode']==mode)&(q.cells==160)&(q.time_s==1800)].sort_values('z_m')
        if len(x)==80 and len(y)==160:
            row={'mode':mode}
            for col in ['w','ice_equiv','T_C']:
                delta=y[col].to_numpy().reshape(80,2).mean(1)-x[col].to_numpy();row[col+'_rmse']=float(np.sqrt(np.mean(delta**2)));row[col+'_max']=float(abs(delta).max())
            ref.append(row)
    pd.DataFrame(ref).to_csv(out/'dynamic_refinement.csv',index=False)
    (out/'summary_v086.json').write_text(json.dumps(dict(version='0.8.6',cases=len(r),success=int((r.status=='ok').sum()),profiles=len(p),d007_observations=nobs,d007_sha256=sha,analytic_cases=len(a)),indent=2))
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--raw',required=True);a.add_argument('--out',required=True);a.add_argument('--workers',type=int,default=4);v=a.parse_args();main(v.raw,v.out,v.workers)
