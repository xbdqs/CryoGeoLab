"""Predeclared sensitivity experiment. Test 4 retrospective, no independent calibration."""
import argparse,json,hashlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace,asdict
import numpy as np
import pandas as pd
from .retained_air1d import RetainedAirSoil
from .coupled_ice1d import CoupledIceColumn,IceOptions,Boundary,RHO,RHO_I
from .coupled_ice_benchmark import obs_data,rmse
ROOT=Path(__file__).resolve().parents[1]

def initial_profile(obs,n=20):
    p=pd.read_csv(obs/'profiles_long.csv'); rows=[]
    for test in range(1,5):
        a=p[(p.test==test)&(p.stage=='Freezing')&(p.profile==1)&p.interior].sort_values('elevation_mm');por=.37 if test<=2 else .32
        for j in range(n):
            lo=100-(j+1)*100/n;hi=100-j*100/n;v=a[(a.elevation_mm>=lo)&(a.elevation_mm<hi)].theta_pct
            med=float(v.median()) if len(v) else float(np.interp((lo+hi)/2,a.elevation_mm,a.theta_pct));raw=med/(100*por)
            rows.append(dict(test=test,cell=j,elevation_mm=(lo+hi)/2,points=len(v),theta_median_pct=med,raw_ratio=raw,ceiling=np.clip(raw,.1,1)))
    return pd.DataFrame(rows)

def execute(job):
    name,soil,op,n,dt,mode,obs=job;c=CoupledIceColumn(.1,n,soil,op)
    temp,water,h,u=obs_data(obs);ts=temp.index.to_numpy();z=temp.columns.to_numpy();end=1700*60
    def boundary(t):return Boundary(float(np.interp(t/60,ts,temp[100]))),Boundary(float(np.interp(t/60,ts,temp[0])),0.)
    t0=np.interp(100-(np.arange(n)+.5)*100/n,z,temp.iloc[0]);t0=np.maximum(t0,.05) if mode=='warm' else t0
    outputs=sorted(set(np.arange(0,1701,10.)*60)|set(u.index*60)|{600*60,1700*60})
    try:
        r,p=c.integrate(0,t0,end,dt,boundary,outputs)
        r=pd.DataFrame(r);p=pd.DataFrame(p);r['case']=name;p['case']=name
        print(name,'OK',r.iloc[-1][['heave_mm','net_water_kg_m2']].to_dict(),flush=True)
        return name,r,p,''
    except (RuntimeError,ValueError,FloatingPointError) as e:
        print(name,'FAILED',str(e),flush=True);return name,None,None,str(e)

def run(out,obs,workers):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);obs=Path(obs)
    ip=initial_profile(obs);ip.to_csv(out/'initial_profiles.csv',index=False)
    # one factor at a time around a full-run candidate; no optimization using late data
    n=20;b=RetainedAirSoil(modulus=100e6);o=IceOptions(.5,2e-10)
    profile=tuple(ip[ip.test==4].ceiling)
    specs=[('base',b,o,'original')]+[(f'air{int(s*100)}',replace(b,ceiling=s),o,'original') for s in [.95,.97,.98,.99]]+[
      ('profile',replace(b,ceiling=profile),o,'original'),('warm',b,o,'warm'),('weight05',replace(b,ice_weight=.5),o,'original'),('weight0',replace(b,ice_weight=0),o,'original'),('profile_weight05',replace(b,ceiling=profile,ice_weight=.5),o,'original'),('cross02',b,replace(o,cross=.2),'original'),('lowK',replace(b,ks=1e-8),o,'original'),('resistance',b,replace(o,reservoir_resistance=1e9),'original')]
    jobs=[(name,s,o,n,120,mode,obs) for name,s,o,mode in specs]
    pd.DataFrame([dict(case=name,mode=mode,cells=n,dt_s=120,**asdict(s),**asdict(o)) for name,s,o,mode in specs]).to_csv(out/'parameters.csv',index=False)
    with ProcessPoolExecutor(max_workers=workers) as pool: rr=list(pool.map(execute,jobs))
    temp,water,h,u=obs_data(obs);z=temp.columns.to_numpy();hist=[];profiles=[];pred=[];scores=[];warm=[];aud=[];fails=[];vol=[]
    for (name,s,o,mode),(_,r,p,error) in zip(specs,rr):
        if error:fails.append(dict(case=name,error=error));continue
        hist.append(r);profiles.append(p);hr=r.set_index('time_s');p0=p[p.time_s==0];v0=float(p0.va.sum()*.1/n*1000)
        # Exact volume identity includes pressure-dependent phase densities and initial ice.
        for sec,a in p.groupby('time_s'):
            ht=float(a.J.sum()*.1/n);elev=(ht-a.depth_m.to_numpy())*1000;order=np.argsort(elev);mins=sec/60
            air=float(a.va.sum()*.1/n*1000);ice=float((a.vi+a.lens_volume-a.I/RHO).sum()*.1/n*1000);liq=float((a.vl-a.L/RHO).sum()*.1/n*1000)
            vol.append(dict(case=name,time_min=mins,air_mm=air,ice_excess_mm=ice,liquid_compression_mm=liq,heave_mm=hr.loc[sec,'heave_mm'],uptake_mm=hr.loc[sec,'net_water_kg_m2']))
            if mins not in temp.index:continue
            pt=np.interp(z,np.r_[0,elev[order],ht*1000],np.r_[temp.loc[mins,0],a.t.to_numpy()[order],temp.loc[mins,100]]);pw=np.interp(z,elev[order],(100*a.vl/a.J).to_numpy()[order])
            for k,zz in enumerate(z):pred.append(dict(case=name,time_min=mins,elevation_mm=zz,pred_temperature_C=pt[k],obs_temperature_C=temp.loc[mins,zz],pred_theta_pct=pw[k],obs_theta_pct=water.loc[mins,zz]))
        pp=pd.DataFrame([x for x in pred if x['case']==name]);
        for regime,lo,hi in [('early',0,600),('later',600,1700)]:
            sub=pp[(pp.time_min>lo)&(pp.time_min<=hi)&pp.elevation_mm.between(20,80)];sh=h[(h.index>lo)&(h.index<=hi)];su=u[(u.index>lo)&(u.index<=hi)]
            errs=[rmse(sub.pred_temperature_C,sub.obs_temperature_C),rmse(sub.pred_theta_pct,sub.obs_theta_pct),rmse(np.interp(sh.index*60,r.time_s,r.heave_mm),sh.observed_mm),rmse(np.interp(su.index*60,r.time_s,r.net_water_kg_m2),su.uptake_mm)]
            scores.append(dict(case=name,regime=regime,temperature_rmse_C=errs[0],water_rmse_pp=errs[1],heave_rmse_mm=errs[2],uptake_rmse_mm=errs[3],objective=np.sqrt(np.mean((np.array(errs)/[.2,5,.5,.5])**2)),initial_air_mm=v0,heave_840_mm=hr.loc[840*60,'heave_mm'],uptake_840_mm=hr.loc[840*60,'net_water_kg_m2'],final_heave_mm=r.heave_mm.iloc[-1],final_uptake_mm=r.net_water_kg_m2.iloc[-1]))
        for zz,ss in pp.groupby('elevation_mm'):
            init=ss[ss.time_min.between(5,30)].dropna(subset=['obs_theta_pct']);joint=ss[(ss.time_min>30)&(ss.obs_temperature_C>.2)&(ss.pred_temperature_C>.2)].dropna(subset=['obs_theta_pct'])
            if len(init) and len(joint):
                tail=joint[joint.time_min>=joint.time_min.max()-30];warm.append(dict(case=name,elevation_mm=zz,last_joint_warm_min=joint.time_min.max(),obs_decline_pp=init.obs_theta_pct.median()-tail.obs_theta_pct.median(),pred_decline_pp=init.pred_theta_pct.median()-tail.pred_theta_pct.median()))
        aud.append(dict(case=name,max_volume=float(abs(p.vl+p.vi+p.va+p.lens_volume+1-s.n0-p.J).max()),max_mass=float(abs(p.L+p.matrix_I+p.lens-p.m).max()),max_stress=float(abs(s.modulus*p.e+s.load-s.biot*p['mix']).max()),max_lens_ledger=float(abs(p.grown-p.melted-p.lens).max()),mass_residual=float(abs(r.mass_residual_kg_m2).max()),heat_residual=float(abs(r.heat_residual_J_m2).max()),min_air=float(p.va.min()),valid=bool(p.valid.eq(1).all())))
    sc=pd.DataFrame(scores);a=pd.DataFrame(aud);vv=pd.DataFrame(vol)
    for _,g in vv.groupby('case'):
        ix=g.index;vv.loc[ix,'identity_residual_mm']=g.heave_mm-g.uptake_mm-(g.air_mm-g.air_mm.iloc[0])-(g.ice_excess_mm-g.ice_excess_mm.iloc[0])-(g.liquid_compression_mm-g.liquid_compression_mm.iloc[0])
    for name,df in [('history',pd.concat(hist)),('profiles',pd.concat(profiles)),('predictions',pd.DataFrame(pred)),('scores',sc),('warm_decline',pd.DataFrame(warm)),('audit',a),('volume_partition',vv),('failures',pd.DataFrame(fails,columns=['case','error']))]:df.to_csv(out/(name+'.csv'),index=False)
    early=sc[sc.regime=='early'].sort_values('objective');early.to_csv(out/'early_ranking.csv',index=False)
    # Pareto dominance on early errors only.
    cols=['temperature_rmse_C','water_rmse_pp','heave_rmse_mm','uptake_rmse_mm'];x=early[cols].to_numpy();early['pareto']= [not np.any(np.all(x<=y,axis=1)&np.any(x<y,axis=1)) for y in x];early.to_csv(out/'pareto.csv',index=False)
    # Local finite differences of 4 early RMSEs (not a likelihood/Fisher analysis).
    b0=early.set_index('case'); dif=[]
    for name,par,delta in [('air99','ceiling',-.01),('weight05','ice_weight',-.5),('cross02','cross',-.3),('lowK','ks_ratio',-.5)]:
        if name in b0.index and 'base' in b0.index:dif.append(dict(parameter=par,step=delta,**dict(zip(cols,(b0.loc[name,cols]-b0.loc['base',cols])/delta))))
    df=pd.DataFrame(dif);df.to_csv(out/'score_sensitivity.csv',index=False)
    summary=dict(version='0.9.3.5',completed=len(hist),failed=len(fails),profile_rows=sum(map(len,profiles)),accepted=int(sum(r.accepted.iloc[-1] for r in hist)),rejected=int(sum(r.rejected.iloc[-1] for r in hist)),selected_early=early.iloc[0]['case'],pareto=early[early.pareto].case.tolist(),max_volume=float(a.max_volume.max()),max_mass=float(a.max_mass.max()),max_stress=float(a.max_stress.max()),max_lens_ledger=float(a.max_lens_ledger.max()),max_mass_residual=float(a.mass_residual.max()),max_heat_residual=float(a.heat_residual.max()),max_volume_identity_residual_mm=float(abs(vv.identity_residual_mm).max()),valid=bool(a.valid.all()),source_hashes={f:hashlib.sha256((obs/f).read_bytes()).hexdigest() for f in ['profiles_long.csv','test4_paired.csv','heave_transfer_predictions.csv','uptake_pairs.csv']})
    (out/'summary_v0935.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary,indent=2));assert summary['valid'] and summary['max_volume']<1e-12 and summary['max_mass_residual']<1e-6 and summary['max_heat_residual']<.2 and summary['max_volume_identity_residual_mm']<1e-6
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--observations',default=str(ROOT/'results/v0931'));p.add_argument('--workers',type=int,default=4);a=p.parse_args();run(a.out,a.observations,a.workers)
