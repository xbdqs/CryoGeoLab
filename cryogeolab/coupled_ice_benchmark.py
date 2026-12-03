"""Predefined mechanism ablation and early-window discrete parameter screening.
Later interval is a retrospective temporal check, not an independent experiment.
"""
import argparse, hashlib, json
from pathlib import Path
from dataclasses import replace, asdict
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from .coupled_ice1d import CoupledIceColumn,IceOptions,UnifiedSoil,Boundary,RHO_I,LF,T0,RHO
ROOT=Path(__file__).resolve().parents[1]

def rmse(x,y):
    d=np.asarray(x)-np.asarray(y);d=d[np.isfinite(d)];return float(np.sqrt(np.mean(d*d))) if len(d) else float('nan')

def obs_data(obs):
    p=pd.read_csv(obs/'test4_paired.csv');temp=p.pivot(index='time_min',columns='elevation_mm',values='temperature_C');water=p.pivot(index='time_min',columns='elevation_mm',values='theta_pct')
    h=pd.read_csv(obs/'heave_transfer_predictions.csv');h=h[(h.train_test==3)&(h.heldout_test==4)].set_index('time_min');u=pd.read_csv(obs/'uptake_pairs.csv');u=u[(u.test==4)&(u.time_min<=1700)].set_index('time_min');return temp,water,h,u

def execute(spec):
    name,n,dt,soil,options,kind,obs=spec
    c=CoupledIceColumn(.1,n,soil,options)
    try:
        if kind in ('mri','mri_early'):
            temp,water,h,u=obs_data(obs);ts=temp.index.to_numpy();z=temp.columns.to_numpy()
            def boundary(t):return Boundary(float(np.interp(t/60,ts,temp[100]))),Boundary(float(np.interp(t/60,ts,temp[0])),0.)
            t0=np.interp(100-(np.arange(n)+.5)*100/n,z,temp.iloc[0]);outputs=sorted(set(np.arange(0,1701,5.)*60)|set(u.index*60));end=(600 if kind=='mri_early' else 1700)*60;outputs=[x for x in outputs if x<=end]
        else:
            cycle=kind=='cycle';sealed=kind=='sealed';end=10800 if cycle else 3600;t0=.2
            def boundary(t):return Boundary(-3 if t<=3600 else 2.),Boundary(.2 if t<=3600 else 2.,None if sealed else 0.)
            outputs=[900,1800,3600]+([5400,7200] if cycle else [])
        r,p=c.integrate(0,t0,end,dt,boundary,outputs)
        r=pd.DataFrame(r);p=pd.DataFrame(p);r['case']=name;p['case']=name
        meta=dict(case=name,kind=kind,cells=n,dt_s=dt,**asdict(options),**{k:v for k,v in asdict(soil).items()})
        print(name,'OK',r.iloc[-1][['heave_mm','net_water_kg_m2','lens_kg_m2','rejected']].to_dict(),flush=True)
        return meta,r,p,None
    except (RuntimeError,ValueError,FloatingPointError) as e:
        print(name,'FAILED',str(e),flush=True);return dict(case=name,kind=kind,cells=n,dt_s=dt,**asdict(options),**asdict(soil)),None,None,str(e)

def specs(obs):
    b=UnifiedSoil();o=IceOptions
    controls=[('control_base',20,60,b,o(),'open'),('control_cross',20,60,b,o(.2),'open'),('control_sp',20,60,b,o(0,2e-10),'open'),('control_both',20,60,b,o(.2,2e-10),'open'),('control_both_sealed',20,60,b,o(.2,2e-10),'sealed'),('control_both_fine',40,30,b,o(.2,2e-10),'open'),('control_both_dt',20,30,b,o(.2,2e-10),'open'),('control_both_cycle',20,60,b,o(.2,2e-10),'cycle')]
    # All candidates specified before running the MRI fits. No late-window optimization.
    candidates=[('mri_base',b,o()),('mri_cross005',b,o(.05)),('mri_cross02',b,o(.2)),('mri_sp',b,o(0,2e-10)),('mri_both',b,o(.2,2e-10)),('mri_both_stiff',replace(b,modulus=100e6),o(.2,2e-10)),('mri_cross_stiff',replace(b,modulus=100e6),o(.2)),('mri_both_lowK',replace(b,modulus=100e6,ks=5e-9),o(.2,2e-10)),('mri_both_strong',replace(b,modulus=100e6),o(.5,2e-10)),('mri_both_resistance',replace(b,modulus=100e6),o(.2,2e-10,reservoir_resistance=1e7))]
    return [(*x,obs) for x in controls]+[(name,20,120,s,o,'mri',obs) for name,s,o in candidates]

def run(out,obs,workers):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);obs=Path(obs)
    jobs=specs(obs)
    pd.DataFrame([dict(case=j[0],cells=j[1],dt_s=j[2],kind=j[5],**asdict(j[3]),**asdict(j[4])) for j in jobs]).to_csv(out/'case_parameters.csv',index=False)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results=list(pool.map(execute,jobs))
        retry=[(*j[:5],'mri_early',j[6]) for j,rr in zip(jobs,results) if j[5]=='mri' and rr[3] is not None]
        results+=list(pool.map(execute,retry))
    hist=[];profiles=[];fail=[];pred=[];heave=[];uptake=[];scores=[];controls=[];warm=[];audit_rows=[]
    temp,water,h,u=obs_data(obs);z=temp.columns.to_numpy()
    for meta,r,p,error in results:
        name=meta['case'];n=meta['cells'];kind=meta['kind']
        if error is not None:fail.append(dict(case=name,error=error));continue
        hist.append(r);profiles.append(p);hr=r.set_index('time_s')
        a=p;H=r
        audit_rows.append(dict(case=name,max_volume=float(abs(a.vl+a.vi+a.va+a.lens_volume+(1-meta['n0'])-a.J).max()),max_mass=float(abs(a.L+a.matrix_I+a.lens-a.m).max()),max_lens_ledger=float(abs(a.grown-a.melted-a.lens).max()),max_stress=float(abs(meta['modulus']*a.e+meta['load']-meta['biot']*a['mix']).max()),max_gcc=float(abs((a.pi/RHO_I-a.p/RHO+LF*np.minimum(a.t,0)/T0)).max()),max_budget_mass=float(abs(H.mass_residual_kg_m2).max()),max_budget_heat=float(abs(H.heat_residual_J_m2).max()),min_air=float(a.va.min()),min_lens=float(a.lens.min()),max_warm_lens=float(H.warm_lens_kg_m2.max()),max_strain=float(H.max_abs_bulk_strain.max()),monotone=bool((a.groupby('cell').grown.diff().fillna(0)>=-1e-12).all() and (a.groupby('cell').melted.diff().fillna(0)>=-1e-12).all()),valid=bool(a.valid.eq(1).all())))
        if kind not in ('mri','mri_early'):
            d=hr.loc[3600].to_dict();d.update(case=name,kind=kind,final_lens_kg_m2=r.iloc[-1].lens_kg_m2,final_heave_mm=r.iloc[-1].heave_mm,final_net_water_kg_m2=r.iloc[-1].net_water_kg_m2);controls.append(d);continue
        for sec,a in p.groupby('time_s',sort=True):
            mins=sec/60
            if mins not in temp.index:continue
            height=float(a.J.sum()*.1/n);elev=(height-a.depth_m.to_numpy())*1000;order=np.argsort(elev);elev=elev[order];theta=(100*a.vl/a.J).to_numpy()[order];temps=a.t.to_numpy()[order]
            predt=np.interp(z,np.r_[0,elev,height*1000],np.r_[temp.loc[mins,0],temps,temp.loc[mins,100]]);predw=np.interp(z,elev,theta)
            for k,zz in enumerate(z):pred.append(dict(case=name,time_min=mins,elevation_mm=zz,pred_temperature_C=predt[k],obs_temperature_C=temp.loc[mins,zz],pred_theta_pct=predw[k],obs_theta_pct=water.loc[mins,zz]))
        for mins,a in h.loc[:r.iloc[-1].time_s/60].iterrows():heave.append(dict(case=name,time_min=mins,observed_mm=a.observed_mm,predicted_mm=hr.loc[mins*60,'heave_mm'],empirical_baseline_mm=a.predicted_mm))
        for mins,a in u.loc[:r.iloc[-1].time_s/60].iterrows():uptake.append(dict(case=name,time_min=mins,observed_mm=a.uptake_mm,predicted_mm=hr.loc[mins*60,'net_water_kg_m2']))
        pp=pd.DataFrame([a for a in pred if a['case']==name]);hh=pd.DataFrame([a for a in heave if a['case']==name]);uu=pd.DataFrame([a for a in uptake if a['case']==name])
        for regime,lo,hi in [('early',0,600),('later',600,1700)]:
            if hi*60 not in hr.index:continue
            sub=pp[(pp.time_min>lo)&(pp.time_min<=hi)&pp.elevation_mm.between(20,80)];sw=sub.dropna(subset=['obs_theta_pct']);sh=hh[(hh.time_min>lo)&(hh.time_min<=hi)];su=uu[(uu.time_min>lo)&(uu.time_min<=hi)]
            errors=[rmse(sub.pred_temperature_C,sub.obs_temperature_C),rmse(sw.pred_theta_pct,sw.obs_theta_pct),rmse(sh.predicted_mm,sh.observed_mm),rmse(su.predicted_mm,su.observed_mm)]
            # Equal weight after prespecified engineering-scale normalization; no uncertainty likelihood claim.
            objective=float(np.sqrt(np.mean((np.array(errors)/[.2,5.,.5,.5])**2)))
            scores.append(dict(case=name,regime=regime,full_run_completed=kind=='mri',temperature_rmse_C=errors[0],water_rmse_pp=errors[1],heave_rmse_mm=errors[2],uptake_rmse_mm=errors[3],objective=objective,empirical_heave_rmse_mm=rmse(sh.empirical_baseline_mm,sh.observed_mm),uptake_count=len(su),final_heave_mm=hr.loc[hi*60,'heave_mm'],final_net_water_mm=hr.loc[hi*60,'net_water_kg_m2'],final_lens_mm=hr.loc[hi*60,'lens_mm']))
        for zz,ss in pp.groupby('elevation_mm'):
            if zz==100:continue
            init=ss[(ss.time_min>=5)&(ss.time_min<=30)].dropna(subset=['obs_theta_pct']);joint=ss[(ss.time_min>30)&(ss.obs_temperature_C>.2)&(ss.pred_temperature_C>.2)].dropna(subset=['obs_theta_pct'])
            if init.empty or joint.empty:continue
            last=joint.iloc[-1];tail=joint[joint.time_min>=last.time_min-30];warm.append(dict(case=name,elevation_mm=zz,last_joint_warm_min=last.time_min,obs_decline_pp=init.obs_theta_pct.median()-tail.obs_theta_pct.median(),pred_decline_pp=init.pred_theta_pct.median()-tail.pred_theta_pct.median()))
    for name,rows in [('history',pd.concat(hist,ignore_index=True)),('profiles',pd.concat(profiles,ignore_index=True)),('control_scores',pd.DataFrame(controls)),('mri_predictions',pd.DataFrame(pred)),('mri_heave',pd.DataFrame(heave)),('mri_uptake',pd.DataFrame(uptake)),('mri_scores',pd.DataFrame(scores)),('mri_warm_decline',pd.DataFrame(warm)),('failures',pd.DataFrame(fail,columns=['case','error'])),('audit_cases',pd.DataFrame(audit_rows))]:rows.to_csv(out/(name+'.csv'),index=False)
    sc=pd.DataFrame(scores);ranking=sc[sc.regime=='early'].sort_values(['objective','case']);ranking.to_csv(out/'early_ranking.csv',index=False)
    a=pd.DataFrame(audit_rows);audit={k:float(a[k].max()) for k in a if k.startswith('max_')};audit.update(min_air=float(a.min_air.min()),min_lens=float(a.min_lens.min()),monotone=bool(a.monotone.all()),valid=bool(a.valid.all()))
    audit['passed']=bool(audit['valid'] and audit['monotone'] and audit['min_air']>=0 and audit['min_lens']>=0 and audit['max_volume']<1e-12 and audit['max_mass']<1e-9 and audit['max_lens_ledger']<1e-9 and audit['max_stress']<1e-6 and audit['max_gcc']<1e-8 and audit['max_budget_mass']<1e-6 and audit['max_budget_heat']<.2)
    summary=dict(version='0.9.3.4',completed=sum(rr[3] is None and rr[0]['kind']!='mri_early' for rr in results),failed=sum(rr[3] is not None and rr[0]['kind']!='mri_early' for rr in results),early_only_completed=sum(rr[3] is None and rr[0]['kind']=='mri_early' for rr in results),profile_rows=sum(len(p) for p in profiles),accepted=int(sum(r.accepted.iloc[-1] for r in hist)),rejected=int(sum(r.rejected.iloc[-1] for r in hist)),selected_early_case=ranking.iloc[0]['case'] if len(ranking) else None,normalization=[.2,5,.5,.5],audit=audit,observation_sha256={f:hashlib.sha256((obs/f).read_bytes()).hexdigest() for f in ['test4_paired.csv','heave_transfer_predictions.csv','uptake_pairs.csv']})
    (out/'summary_v0934.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary,indent=2),flush=True);assert audit['passed']
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--observations',default=str(ROOT/'results/v0931'));p.add_argument('--workers',type=int,default=4);a=p.parse_args();run(a.out,a.observations,a.workers)
