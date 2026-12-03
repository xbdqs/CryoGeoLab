"""Controlled transition tests and uncalibrated MRI Test 4 boundary-driven pilot."""
import argparse, hashlib,json
from pathlib import Path
from dataclasses import replace
import numpy as np
import pandas as pd
from .unified1d import UnifiedSoil,UnifiedColumn,Boundary,RHO,RHO_I,LF,T0
from .saturated1d import SaturatedSoil,SaturatedColumn

ROOT=Path(__file__).resolve().parents[1]
def rmse(x,y):return float(np.sqrt(np.mean((np.asarray(x)-np.asarray(y))**2)))
def run(out,observations=ROOT/'results/v0931'):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);obs=Path(observations)
    base=UnifiedSoil();history=[];profiles=[];scores=[];metadata=[];mri_pred=[];mri_scores=[];uptake=[];heave=[];failures=[]
    def execute(name,n,dt,s,b,end,outputs,p0=0.,t0=.2,length=.1):
        c=UnifiedColumn(length,n,s); r,pr=c.integrate(p0,t0,end,dt,b,outputs)
        for a in r:a.update(case=name,cells=n,dt_s=dt)
        for a in pr:a.update(case=name,cells=n,dt_s=dt)
        history.extend(r);profiles.extend(pr);metadata.append(dict(case=name,n0=s.n0,modulus_pa=s.modulus,biot=s.biot,load_pa=s.load,rigid=s.rigid,ks_m_s=s.ks,air_entry_pa=s.air_entry,suction_scale_pa=s.suction_scale,pressure_shift=s.pressure_shift,tension_limit_pa=s.tension_limit,reference_length_m=length))
        print(name, 'completed',r[-1]['accepted'],r[-1]['rejected'],flush=True);return r,pr
    def score(name,r,pr,checkpoint):
        h=next(a for a in r if a['time_s']==checkpoint);f=[a for a in pr if a['time_s']==checkpoint]
        scores.append(dict(case=name,cells=h['cells'],dt_s=h['dt_s'],checkpoint_s=checkpoint,heave_mm=h['heave_mm'],net_water_kg_m2=h['net_water_kg_m2'],ice_kg_m2=h['ice_kg_m2'],min_saturation=min(a['S'] for a in f),air_volume_mm=sum(a['va'] for a in f)*next(a['reference_length_m'] for a in metadata if a['case']==name)/len(f)*1000,min_pw_pa=h['minimum_pw_pa'],max_pi_pa=h['maximum_pi_pa'],final_heave_mm=r[-1]['heave_mm'],final_net_water_kg_m2=r[-1]['net_water_kg_m2'],accepted=r[-1]['accepted'],rejected=r[-1]['rejected']))
    # exactly saturated reduction at state level and transient weak cooling, pressure-shift disabled
    s0=replace(base,pressure_shift=0.)
    old=SaturatedSoil();p=np.array([0,1e4,2e5]);T=np.array([2.,-.15,-.5]);a=old.state(p,T);b=s0.state(p,T)
    reduction=[dict(quantity=k,max_abs_difference=float(np.max(abs(a[k]-b[k])))) for k in a if k!='valid']
    rr,_=SaturatedColumn(.1,20,old).integrate(0,.2,3600,60,lambda t:(Boundary(-.5),Boundary(.2,0)))
    r,pr=execute('saturated_limit',20,60,s0,lambda t:(Boundary(-.5),Boundary(.2,0)),3600,[1800]);score('saturated_limit',r,pr,3600)
    for k in ['heave_mm','net_water_kg_m2','ice_kg_m2','minimum_pw_pa','maximum_pi_pa']:reduction.append(dict(quantity='transient_'+k,max_abs_difference=abs(r[-1][k]-rr[-1][k])))
    # freeze cases and 3-level grid refinement of strong open case, plus independent dt sensitivity
    for cold,n,dt,op,cycle in [(-.5,20,60,True,False),(-1,20,60,True,False),(-1,20,60,False,False),(-3,20,60,True,False),(-3,20,60,False,False),(-3,40,30,True,False),(-3,80,15,True,False),(-3,40,15,True,False),(-3,20,60,True,True)]:
        name=f'cold{abs(cold):g}_{"open" if op else "closed"}_{n}_dt{dt}'+('_cycle' if cycle else '')
        end=10800 if cycle else 3600
        r,pr=execute(name,n,dt,base,lambda t:(Boundary(cold if t<=3600 else 2.),Boundary(.2 if t<=3600 else 2.,0. if op else None)),end,[900,1800,3600]+([5400,7200] if cycle else []));score(name,r,pr,3600)
    # Warm drying and rewetting through both boundaries, and sealed uniform unsaturated equilibrium.
    for n in (10,20):
        name=f'warm_dry_wet_{n}';r,pr=execute(name,n,60,base,lambda t:(Boundary(2,-50000 if t<=3600 else 0),Boundary(2,-50000 if t<=3600 else 0)),7200,[1800,3600,5400],t0=2.,length=.04);score(name,r,pr,3600)
    # MRI observation inputs are archived v0931 outputs, no fitting to these data.
    files=['test4_paired.csv','heave_transfer_predictions.csv','uptake_pairs.csv']; provenance={f:hashlib.sha256((obs/f).read_bytes()).hexdigest() for f in files}
    paired=pd.read_csv(obs/files[0]); temp=paired.pivot(index='time_min',columns='elevation_mm',values='temperature_C');wat=paired.pivot(index='time_min',columns='elevation_mm',values='theta_pct');ts=temp.index.to_numpy();z=temp.columns.to_numpy();
    hv=pd.read_csv(obs/files[1]);hv=hv[(hv.train_test==3)&(hv.heldout_test==4)].set_index('time_min');up=pd.read_csv(obs/files[2]);up=up[(up.test==4)&(up.time_min<=1700)].set_index('time_min');
    if not np.isfinite(temp.loc[:1700].to_numpy()).all():raise ValueError('invalid boundary data')
    def b(t):return Boundary(float(np.interp(t/60,ts,temp[100]))),Boundary(float(np.interp(t/60,ts,temp[0])),0.)
    outputs=sorted(set(np.arange(0,1701,5.)*60)|set(up.index*60))
    for name,n,dt,s,warm in [('mri_base',20,120,base,False),('mri_fine',40,60,base,False),('mri_warm_initial',20,120,base,True),('mri_stiff',20,120,replace(base,modulus=100e6),False),('mri_no_shift',20,120,replace(base,pressure_shift=0.),False),('mri_wide_retention',20,120,replace(base,suction_scale=100000.),False)]:
        zi=100-(np.arange(n)+.5)*100/n;ini=temp.iloc[0].to_numpy().copy();
        if warm:ini[-1]=ini[-2] # no observed interior point in upper 20 mm; alternative warm initialization
        t0=np.interp(zi,z,ini)
        try:r,pr=execute(name,n,dt,s,b,1700*60,outputs,t0=t0)
        except (RuntimeError,ValueError) as exc:
            failures.append(dict(case=name,detail=str(exc)));print(name,'FAILED',str(exc),flush=True);continue
        score(name,r,pr,1700*60);m=pd.DataFrame(pr);h=pd.DataFrame(r).set_index('time_s'); initial_ice=r[0]['ice_kg_m2']; initial_height=float(np.sum(m[m.time_s==0].J)*.1/n*1000)
        for time,a in m.groupby('time_s',sort=True):
            mins=time/60
            if mins not in temp.index:continue
            height=float(a.J.sum()*.1/n);elev=(height-a.depth_m.to_numpy())*1000;order=np.argsort(elev);elev=elev[order];theta=(100*a.vl/a.J).to_numpy()[order];temps=a.t.to_numpy()[order];bt=b(time)
            predt=np.interp(z,np.r_[0,elev,height*1000],np.r_[bt[1].temperature,temps,bt[0].temperature]);predw=np.interp(z,elev,theta)
            for k,zz in enumerate(z):mri_pred.append(dict(case=name,time_min=mins,elevation_mm=zz,pred_temperature_C=predt[k],obs_temperature_C=temp.loc[mins,zz],pred_theta_pct=predw[k],obs_theta_pct=wat.loc[mins,zz]))
        for mins,a in hv.iterrows():heave.append(dict(case=name,time_min=mins,observed_mm=a.observed_mm,predicted_mm=h.loc[mins*60,'heave_mm'],empirical_baseline_mm=a.predicted_mm))
        for mins,a in up.iterrows():uptake.append(dict(case=name,time_min=mins,observed_mm=a.uptake_mm,predicted_mm=h.loc[mins*60,'net_water_kg_m2']))
        pp=pd.DataFrame([a for a in mri_pred if a['case']==name]);hh=pd.DataFrame([a for a in heave if a['case']==name]);uu=pd.DataFrame([a for a in uptake if a['case']==name]);
        for regime,lo,hi in [('early',0,600),('later',600,1700)]:
            sub=pp[(pp.time_min>lo)&(pp.time_min<=hi)&pp.elevation_mm.between(20,80)];sw=sub.dropna(subset=['obs_theta_pct']); sh=hh[(hh.time_min>lo)&(hh.time_min<=hi)];su=uu[(uu.time_min>lo)&(uu.time_min<=hi)];
            mri_scores.append(dict(case=name,regime=regime,cells=n,dt_s=dt,initial_ice_kg_m2=initial_ice,initial_height_mm=initial_height,temperature_rmse_C=rmse(sub.pred_temperature_C,sub.obs_temperature_C),water_rmse_pp=rmse(sw.pred_theta_pct,sw.obs_theta_pct),heave_rmse_mm=rmse(sh.predicted_mm,sh.observed_mm),empirical_heave_rmse_mm=rmse(sh.empirical_baseline_mm,sh.observed_mm),uptake_rmse_mm=rmse(su.predicted_mm,su.observed_mm),uptake_count=len(su),final_net_water_kg_m2=h.loc[hi*60,'net_water_kg_m2'],final_heave_mm=h.loc[hi*60,'heave_mm']))
    for name,rows in [('unified_scores',scores),('unified_history',history),('unified_profiles',profiles),('case_parameters',metadata),('saturated_reduction',reduction),('mri_predictions',mri_pred),('mri_scores',mri_scores),('mri_heave',heave),('mri_uptake',uptake)]:pd.DataFrame(rows).to_csv(out/(name+'.csv'),index=False)
    pd.DataFrame(failures,columns=['case','detail']).to_csv(out/'mri_failures.csv',index=False)
    a=pd.DataFrame(profiles).merge(pd.DataFrame(metadata),on='case');h=pd.DataFrame(history);active=a.x>0
    audit=dict(max_volume_residual=float(abs(a.vl+a.vi+a.va-(a.J-(1-a.n0))).max()),max_phase_mass_residual=float(abs(a.L+a.I-a.m).max()),max_saturation_residual=float(abs((a.vl+a.vi)/(a.J-(1-a.n0))-a.S).max()),max_gcc_residual_J_kg=float(abs(a.loc[active,'pi']/RHO_I-a.loc[active,'p']/RHO+LF*a.loc[active,'t']/T0).max()),max_stress_residual_pa=float(abs(a.modulus_pa*a.e+a.load_pa-a.biot*a['mix']).max()),max_mass_residual_kg_m2=float(abs(h.mass_residual_kg_m2).max()),max_heat_residual_J_m2=float(abs(h.heat_residual_J_m2).max()),min_air_reference_volume=float(a.va.min()),min_saturation=float(a.S.min()),max_saturation=float(a.S.max()),min_gauge_pw_pa=float(a.p.min()),tensile_snapshot_cells=int(a.tensile.sum()),valid_states=bool(a.valid.eq(1).all()),accepted=int(h.groupby('case').accepted.max().sum()),rejected=int(h.groupby('case').rejected.max().sum()))
    audit['passed']=bool(audit['valid_states'] and audit['min_air_reference_volume']>=0 and 0<=audit['min_saturation']<=audit['max_saturation']<=1 and audit['max_volume_residual']<1e-12 and audit['max_phase_mass_residual']<1e-10 and audit['max_saturation_residual']<1e-12 and audit['max_gcc_residual_J_kg']<1e-8 and audit['max_stress_residual_pa']<1e-7 and audit['max_mass_residual_kg_m2']<1e-6 and audit['max_heat_residual_J_m2']<.2)
    (out/'audit_v0933.json').write_text(json.dumps(audit,indent=2)+'\n');assert audit['passed'],audit
    summary=dict(version='0.9.3.3',controlled_cases=12,mri_completed=len(mri_scores)//2,mri_failed=len(failures),profile_rows=len(a),history_rows=len(h),observation_sha256=provenance,scope='phenomenological atmospheric gas reservoir and condensed-phase retention; MRI boundary-driven pilot without parameter fitting or segregation',audit=audit)
    (out/'summary_v0933.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary,indent=2),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--observations',default=str(ROOT/'results/v0931'));a=p.parse_args();run(a.out,a.observations)
