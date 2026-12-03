"""v0.9.3.2 controlled numerical tests. No fit to MRI observations."""
import argparse,json
from pathlib import Path
from dataclasses import replace
import numpy as np
import pandas as pd
from .saturated1d import SaturatedSoil,SaturatedColumn,Boundary,RHO,G,T0,LF,RHO_I
from .multiphase1d import saturated_cell
from .consolidation import average_degree

def run(out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    base=SaturatedSoil(); histories=[]; profiles=[]; scores=[]; limits=[]; warm=[]; single=[]
    def execute(name,n,dt,s,b,end,outputs,p0=0.,t0=.2,length=.1):
        c=SaturatedColumn(length,n,s);r,pr=c.integrate(p0,t0,end,dt,b,outputs)
        for row in r:row.update(case=name,cells=n,dt_s=dt)
        for row in pr:row.update(case=name,cells=n,dt_s=dt)
        histories.extend(r);profiles.extend(pr)
        return r,pr
    for name,n,dt,s,open_,cold,cycle in [
      ('closed20',20,60,base,False,-.5,False),('closed40',40,30,base,False,-.5,False),('closed80',80,15,base,False,-.5,False),('closed40_dt15',40,15,base,False,-.5,False),
      ('open20',20,60,base,True,-.5,False),('open40',40,30,base,True,-.5,False),('rigid20',20,60,replace(base,rigid=True),False,-.2,False),
      ('cycle_closed',20,60,base,False,-.5,True),('cycle_open',20,60,base,True,-.5,True)]:
        end=10800 if cycle else 3600
        b=lambda t:(Boundary(cold if t<=3600 else .5),Boundary(.2,0. if open_ else None))
        r,pr=execute(name,n,dt,s,b,end,[900,1800,3600]+([5400,7200] if cycle else [])); fr=next(a for a in r if a['time_s']==3600)
        scores.append(dict(case=name,cells=n,dt_s=dt,open_bottom=open_,rigid=s.rigid,cold_C=cold,freeze_ice_kg_m2=fr['ice_kg_m2'],freeze_heave_mm=fr['heave_mm'],freeze_water_kg_m2=fr['net_water_kg_m2'],freeze_min_pw_pa=fr['minimum_pw_pa'],freeze_max_pw_pa=fr['maximum_pw_pa'],freeze_max_pi_pa=fr['maximum_pi_pa'],final_ice_kg_m2=r[-1]['ice_kg_m2'],final_heave_mm=r[-1]['heave_mm'],final_net_water_kg_m2=r[-1]['net_water_kg_m2'],accepted=r[-1]['accepted'],rejected=r[-1]['rejected'],max_mass_residual=max(abs(a['mass_residual_kg_m2']) for a in r),max_heat_residual=max(abs(a['heat_residual_J_m2']) for a in r)))
        print(name,flush=True)
    # Independent linearized pressure diffusion: small pressure perturbation, warm, single drainage.
    cv=base.ks/(RHO*G*(1/base.modulus+base.n0/base.kw));ref=float(average_degree(60,cv,.1))
    for n in (10,20,40,80):
        dt=20/n; r,pr=execute(f'warm{n}',n,dt,base,lambda t:(Boundary(2.,0),Boundary(2.)),60,[],p0=10000.,t0=2.)
        final=[a for a in pr if a['time_s']==60]; u=1-np.mean([a['p'] for a in final])/10000
        warm.append(dict(cells=n,dt_s=dt,cv_m2_s=cv,numerical_degree=u,reference_degree=ref,absolute_error=abs(u-ref)))
    # Independent prior prescribed-phase closed cell at actual transient final T and fraction.
    for modulus in (30e6,100e6):
        s=replace(base,modulus=modulus);r,pr=execute(f'cell_{modulus:g}',1,2,s,lambda t:(Boundary(-.2),Boundary(-.2)),600,[],length=.005)
        a=pr[-1];refcell=saturated_cell(a['t'],a['x'],n0=s.n0,modulus_pa=modulus,biot=s.biot)
        single.append(dict(modulus_pa=modulus,temperature_C=a['t'],ice_mass_fraction=a['x'],pw_pa=a['p'],reference_pw_pa=refcell['pw_pa'],pw_abs_error_pa=abs(a['p']-refcell['pw_pa']),pi_pa=a['pi'],reference_pi_pa=refcell['pi_pa'],strain=a['e'],reference_strain=refcell['strain']))
    # Do not clip negative absolute pressure; record unsupported cold cases as failures.
    for cold in (-.5,-1.,-3.):
        try:
            r,_=SaturatedColumn(.1,20,base).integrate(0.,.2,3600,60,lambda t:(Boundary(cold),Boundary(.2,0.)))
            limits.append(dict(cold_C=cold,status='completed',detail='',last_pw_pa=r[-1]['minimum_pw_pa']))
        except RuntimeError as exc:limits.append(dict(cold_C=cold,status='rejected',detail=str(exc),last_pw_pa=np.nan))
    for name,rows in [('saturated_scores',scores),('saturated_history',histories),('saturated_profiles',profiles),('warm_diffusion',warm),('closed_cell_reference',single),('validity_limits',limits)]:pd.DataFrame(rows).to_csv(out/(name+'.csv'),index=False)
    a=pd.DataFrame(profiles);h=pd.DataFrame(histories);active=a.x>0
    audit=dict(max_volume_residual=float(abs(a.vl+a.vi-(a.J-(1-base.n0))).max()),max_mass_phase_residual=float(abs(a.L+a.I-a.m).max()),max_gcc_residual_J_kg=float(abs(a.loc[active,'pi']/RHO_I-a.loc[active,'p']/RHO+LF*a.loc[active,'t']/T0).max()),max_stress_residual_pa=float(abs(base.modulus*a.loc[~a.case.str.startswith(('rigid','cell_')),'e']-a.loc[~a.case.str.startswith(('rigid','cell_')),'mix']).max()),max_mass_residual_kg_m2=float(abs(h.mass_residual_kg_m2).max()),max_heat_residual_J_m2=float(abs(h.heat_residual_J_m2).max()),max_nonlinear_residual=float(h.max_nonlinear_residual.max()),minimum_absolute_water_pressure_pa=float(a.p.min()+101325),valid_states=bool(a.valid.eq(1).all()),accepted=int(h.groupby('case').accepted.max().sum()),rejected=int(h.groupby('case').rejected.max().sum()))
    audit['passed']=bool(audit['valid_states'] and audit['max_volume_residual']<1e-12 and audit['max_mass_phase_residual']<1e-10 and audit['max_gcc_residual_J_kg']<1e-8 and audit['max_stress_residual_pa']<1e-7 and audit['max_mass_residual_kg_m2']<1e-7 and audit['max_heat_residual_J_m2']<.1 and audit['minimum_absolute_water_pressure_pa']>=0)
    (out/'audit_v0932.json').write_text(json.dumps(audit,indent=2)+'\n');assert audit['passed'],audit
    summary=dict(version='0.9.3.2',freeze_cases=len(scores),warm_cases=len(warm),cell_cases=len(single),limit_cases=len(limits),profile_rows=len(a),history_rows=len(h),scope='controlled saturated THM prototype; no MRI calibration or segregation',audit=audit)
    (out/'summary_v0932.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);run(p.parse_args().out)
