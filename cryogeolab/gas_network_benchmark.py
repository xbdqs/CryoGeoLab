"""Predeclared exploratory tests; no parameter fitting to MRI heave or uptake."""
from dataclasses import asdict,replace
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse,json,hashlib
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from .gas_network1d import GasSoil,GasNetworkColumn,Reservoir,IceOptions,Boundary,PATM,RA,T0,RHO,RHO_I,LF
from .coupled_ice_benchmark import obs_data,rmse
ROOT=Path(__file__).resolve().parents[1]

def warm_reference(pR0=20000.,S0=.9,length=.1,soil=GasSoil(rigid=True),net=Reservoir(),T=2.):
    # Independent equilibrium from gas and total water masses, no time integrator.
    assert soil.rigid and soil.retention_exponent==2
    def pa(p,s):return p+soil.air_entry+soil.suction_scale*np.sqrt(((1-soil.residual_saturation)/(s-soil.residual_saturation))**2-1)
    a0=(1-S0)*(PATM+pa(0,S0))
    def sat(p):return brentq(lambda s:(1-s)*(PATM+pa(p,s))-a0,soil.residual_saturation+1e-6,1-1e-12)
    p=brentq(lambda p:length*soil.n0*RHO*(sat(p)*(1+p/soil.kw)-S0)+net.capacity*(p-pR0),0,pR0)
    return dict(reference_pressure_pa=p,reference_saturation=sat(p),reference_uptake_kg_m2=net.capacity*(pR0-p))

def specs():
    s=GasSoil(modulus=100e6);o=IceOptions(.5,2e-10);r=Reservoir();rf=Reservoir(feed_conductance=1e-5)
    return [
      ('warm_equilibrium','equilibrium',1,60,GasSoil(rigid=True),IceOptions(),r,None,.9),
      ('warm_vent','vent',10,30,GasSoil(rigid=True,gas_mobility=1e-8),IceOptions(),None,0.,.8),
      ('sealed','sealed',20,60,s,o,None,None,.98),
      ('fixed','freeze',20,60,s,o,None,None,.98),
      ('finite','freeze',20,60,s,o,r,None,.98),
      ('finite_stiff','freeze',20,60,s,o,replace(r,capacity=1e-5),None,.98),
      ('recharged','freeze',20,60,s,o,rf,None,.98),
      ('vented','freeze',20,60,replace(s,gas_mobility=1e-9),o,None,0.,.98),
      ('refined','freeze',40,30,s,o,r,None,.98),
      ('cycle','cycle',20,60,s,o,r,None,.98),
      ('mri_fixed','mri',20,120,s,o,None,None,.98),
      ('mri_finite','mri',20,120,s,o,r,None,.98),
      ('mri_recharged','mri',20,120,s,o,rf,None,.98),
      ('mri_vent','mri',20,120,replace(s,gas_mobility=1e-9),o,None,0.,.98),
      ('mri_capillary','mri',20,120,replace(s,capillary_freezing=True),o,None,None,.98),
      ('mri_weight05','mri',20,120,replace(s,ice_weight=.5),o,None,None,.98)]

def execute(job):
    name,kind,n,dt,soil,op,net,vent,S,obs=job;c=GasNetworkColumn(.1,n,soil,op,net,vent);p0=pr=0.
    if kind=='mri':
        temp,water,h,u=obs_data(obs);ts=temp.index.to_numpy();z=temp.columns.to_numpy();end=1700*60
        t0=np.interp(100-(np.arange(n)+.5)*100/n,z,temp.iloc[0]);out=sorted(set(np.arange(0,1701,10.)*60)|set(u.index*60))
        def boundary(t):return Boundary(float(np.interp(t/60,ts,temp[100]))),Boundary(float(np.interp(t/60,ts,temp[0])),0.)
    elif kind=='equilibrium':
        t0=2.;end=7200;out=[600,1800,3600];pr=20000.
        def boundary(t):return Boundary(2.),Boundary(2.,0.)
    elif kind=='vent':
        t0=2.;p0=-20000.;end=3600;out=[300,600,1800]
        def boundary(t):return Boundary(2.),Boundary(2.,p0)
    else:
        t0=.2;end=10800 if kind=='cycle' else 3600;out=[900,1800,2700,3600]+([5400,7200,9000] if kind=='cycle' else [])
        def boundary(t):return Boundary(-3. if t<=3600 else 2.),Boundary(.2 if t<=3600 else 2.,None if kind=='sealed' else 0.)
    try:
        r,p=c.integrate_network(p0,t0,S,end,dt,boundary,out,pr=pr);r=pd.DataFrame(r);p=pd.DataFrame(p);r['case']=name;p['case']=name
        print(name,'OK',r.iloc[-1][['heave_mm','net_water_kg_m2','air_mm','reservoir_pressure_pa','rejected']].to_dict(),flush=True);return name,r,p,''
    except (RuntimeError,ValueError,FloatingPointError) as e:
        print(name,'FAILED',str(e),flush=True);return name,None,None,str(e)

def run(out,obs,workers):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);obs=Path(obs);jobs=specs()
    pd.DataFrame([dict(case=name,kind=kind,cells=n,dt_s=dt,initial_S=S,vent_top_pa=vent,**asdict(soil),**asdict(op),**{'reservoir_'+k:v for k,v in asdict(net).items()}) if net else dict(case=name,kind=kind,cells=n,dt_s=dt,initial_S=S,vent_top_pa=vent,**asdict(soil),**asdict(op)) for name,kind,n,dt,soil,op,net,vent,S in jobs]).to_csv(out/'parameters.csv',index=False)
    with ProcessPoolExecutor(max_workers=workers) as pool:rr=list(pool.map(execute,[(*job,obs) for job in jobs]))
    hist=[];profiles=[];audit=[];fails=[];scores=[];pred=[];warm=[];mri=[];ref=[];temp,water,h,u=obs_data(obs);z=temp.columns.to_numpy()
    for job,(_,r,p,error) in zip(jobs,rr):
        name,kind,n,dt,s,op,net,vent,S=job
        if error:fails.append(dict(case=name,error=error));continue
        hist.append(r);profiles.append(p);f=r.iloc[-1];a0=r.iloc[0]
        scores.append(dict(case=name,kind=kind,final_time_s=f.time_s,final_heave_mm=f.heave_mm,final_uptake_mm=f.net_water_kg_m2,initial_air_mm=a0.air_mm,final_air_mm=f.air_mm,final_gas_kg_m2=f.gas_kg_m2,net_gas_kg_m2=f.net_gas_kg_m2,final_reservoir_pressure_pa=f.reservoir_pressure_pa,final_reservoir_mass_kg_m2=f.reservoir_mass_kg_m2,external_water_kg_m2=f.external_water_kg_m2,final_lens_kg_m2=f.lens_kg_m2,accepted=int(f.accepted),rejected=int(f.rejected)))
        audit.append(dict(case=name,volume=float(abs(1-s.n0+p.vl+p.vi+p.va+p.lens_volume-p.J).max()),mass=float(abs(p.L+p.matrix_I+p.lens-p.m).max()),ideal_gas=float(abs((PATM+p.pa)*p.va-p.gas*RA*(T0+p.t)).max()),stress=float(abs(s.modulus*p.e+s.load-s.biot*p['mix']).max()) if not s.rigid else 0.,clapeyron=float(abs(p.pi/RHO_I-p.p/RHO+LF*np.minimum(p.t,0)/T0).max()),lens=float(abs(p.grown-p.melted-p.lens).max()),water_budget=float(abs(r.mass_residual_kg_m2).max()),gas_budget=float(abs(r.gas_residual_kg_m2).max()),heat_budget=float(abs(r.heat_residual_J_m2).max()),network_budget=float(abs(r.network_residual_kg_m2).max()),valid=bool(p.valid.eq(1).all()),min_air=float(p.va.min()),max_abs_bulk_strain=float(abs(p.bulk_strain).max()),max_warm_lens_kg_m2=float(p[p.t>0].groupby('time_s').lens.sum().max()*.1/n) if (p.t>0).any() else 0.))
        if kind=='equilibrium':
            q=warm_reference();q.update(case=name,numeric_pressure_pa=f.reservoir_pressure_pa,numeric_saturation=f.min_saturation,numeric_uptake_kg_m2=f.net_water_kg_m2);q['pressure_abs_error_pa']=abs(q['numeric_pressure_pa']-q['reference_pressure_pa']);ref.append(q)
        if kind!='mri':continue
        for sec,a in p.groupby('time_s'):
            mins=sec/60
            if mins not in temp.index:continue
            ht=a.J.sum()*.1/n;elev=(ht-a.depth_m.to_numpy())*1000;order=np.argsort(elev)
            pt=np.interp(z,np.r_[0,elev[order],ht*1000],np.r_[temp.loc[mins,0],a.t.to_numpy()[order],temp.loc[mins,100]]);pw=np.interp(z,elev[order],(100*a.vl/a.J).to_numpy()[order])
            for k,zz in enumerate(z):pred.append(dict(case=name,time_min=mins,elevation_mm=zz,pred_temperature_C=pt[k],obs_temperature_C=temp.loc[mins,zz],pred_theta_pct=pw[k],obs_theta_pct=water.loc[mins,zz]))
        pp=pd.DataFrame([x for x in pred if x['case']==name]);hr=r.set_index('time_s')
        for regime,lo,hi in [('early',0,600),('later',600,1700)]:
            sub=pp[(pp.time_min>lo)&(pp.time_min<=hi)&pp.elevation_mm.between(20,80)];sh=h[(h.index>lo)&(h.index<=hi)];su=u[(u.index>lo)&(u.index<=hi)]
            errs=[rmse(sub.pred_temperature_C,sub.obs_temperature_C),rmse(sub.pred_theta_pct,sub.obs_theta_pct),rmse(np.interp(sh.index*60,r.time_s,r.heave_mm),sh.observed_mm),rmse(np.interp(su.index*60,r.time_s,r.net_water_kg_m2),su.uptake_mm)]
            mri.append(dict(case=name,regime=regime,temperature_rmse_C=errs[0],water_rmse_pp=errs[1],heave_rmse_mm=errs[2],uptake_rmse_mm=errs[3],objective=np.sqrt(np.mean((np.array(errs)/[.2,5,.5,.5])**2)),uptake_840_mm=hr.loc[840*60,'net_water_kg_m2'],final_heave_mm=f.heave_mm))
        for zz,ss in pp.groupby('elevation_mm'):
            init=ss[ss.time_min.between(5,30)].dropna(subset=['obs_theta_pct']);joint=ss[(ss.time_min>30)&(ss.obs_temperature_C>.2)&(ss.pred_temperature_C>.2)].dropna(subset=['obs_theta_pct'])
            if len(init) and len(joint):
                tail=joint[joint.time_min>=joint.time_min.max()-30];warm.append(dict(case=name,elevation_mm=zz,last_joint_warm_min=joint.time_min.max(),obs_decline_pp=init.obs_theta_pct.median()-tail.obs_theta_pct.median(),pred_decline_pp=init.pred_theta_pct.median()-tail.pred_theta_pct.median()))
    a=pd.DataFrame(audit);sc=pd.DataFrame(scores)
    for name,df in [('history',pd.concat(hist)),('profiles',pd.concat(profiles)),('audit',a),('scores',sc),('failures',pd.DataFrame(fails,columns=['case','error'])),('warm_reference',pd.DataFrame(ref)),('mri_predictions',pd.DataFrame(pred)),('mri_scores',pd.DataFrame(mri)),('warm_decline',pd.DataFrame(warm))]:df.to_csv(out/(name+'.csv'),index=False)
    summary=dict(version='0.9.3.6',completed=len(hist),failed=len(fails),control_completed=int((sc.kind!='mri').sum()),mri_completed=int((sc.kind=='mri').sum()),profile_rows=sum(map(len,profiles)),accepted=int(sc.accepted.sum()),rejected=int(sc.rejected.sum()),audit_max={k:float(a[k].max()) for k in ['volume','mass','ideal_gas','stress','clapeyron','lens','water_budget','gas_budget','heat_budget','network_budget','max_warm_lens_kg_m2']},valid=bool(a.valid.all()),reference=ref,source_hashes={f:hashlib.sha256((obs/f).read_bytes()).hexdigest() for f in ['test4_paired.csv','heave_transfer_predictions.csv','uptake_pairs.csv']})
    (out/'summary_v0936.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary,indent=2));assert summary['valid'] and summary['control_completed']==10 and summary['mri_completed']==6 and summary['audit_max']['volume']<1e-12 and summary['audit_max']['mass']<1e-9 and summary['audit_max']['ideal_gas']<1e-8 and summary['audit_max']['lens']<1e-9 and summary['audit_max']['water_budget']<1e-6 and summary['audit_max']['gas_budget']<1e-8 and summary['audit_max']['heat_budget']<.2 and summary['audit_max']['network_budget']<1e-6 and ref[0]['pressure_abs_error_pa']<.1
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--observations',default=str(ROOT/'results/v0931'));p.add_argument('--workers',type=int,default=4);a=p.parse_args();run(a.out,a.observations,a.workers)
