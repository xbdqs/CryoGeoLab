import argparse,json,hashlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from .dynamic_benchmark import setup
from .mechanical1d import MechanicalLaw
from .mechanical_adaptive import MechanicalControl
from .irreversible1d import CollapseLaw
from .segregation1d import SegregationLaw,integrate
from .multiphase1d import MultiphaseColumn,MultiphaseOptions,pressure_diagnostics,saturated_cell,fringe_integral
from .thermal import RHO_I
from .open1d import OpenBoundary
from .thaw_law import ThawCompressionLaw

def slopes():
    path=Path(__file__).resolve().parents[1]/'results/v040/eligible_stages.csv';df=pd.read_csv(path);r=[]
    for tid,g in df.groupby('test_id'):
        p=g.sigma_v.to_numpy();y=g.strain.to_numpy()
        if p.min()>25 or p.max()<100:continue
        law=ThawCompressionLaw.fit(p,y);r.append(dict(test_id=tid,source_id=g.source_id.iloc[0],slope_pct=law.slope_pct,increment_25_50_pct=float(law.increment_pct(25,50)),increment_25_100_pct=float(law.increment_pct(25,100))))
    return pd.DataFrame(r),hashlib.sha256(path.read_bytes()).hexdigest()

def trial(task):
    name,n,load,water,opened,cycles,slope,scale,strict,enabled,sp,integrated,collapse_fraction,resistance=task
    s=setup('dynamic');length=.04;h0=np.full(n,float(s.from_water(water)));t0=np.full(n,2.);law=MechanicalLaw(modulus_pa=5e6,load_pa=load*1000);collapse=CollapseLaw(slope,load,scale,enabled);c=MultiphaseColumn(length,n,s,law,h0,collapse,SegregationLaw(sp=sp),MultiphaseOptions(integrated,collapse_fraction,resistance),gravity=False);c.soil.initialize(h0,t0);h,t=h0.copy(),t0.copy();initial=c.soil.state(h,t);_,edge0=c.geometry(initial);ctl=MechanicalControl(min_dt=.001,max_dt=120.,water=.0005 if strict else .001,ice=.00025 if strict else .001,temperature=.005 if strict else .02,strain=.000125 if strict else .00025,front=.0005 if strict else .001)
    rows=[];profile=[];trace=[];bud=[];offset=0.;status={'status':'ok','message':''}
    def record(phase,ti,hh,tt,mat):
        a=mat.state(hh,tt);z,edge=c.geometry(a);pdg=pressure_diagnostics(hh,tt,a,law.load_pa,law.biot);rows.append(dict(case=name,cells=n,phase=phase,time_s=ti,height_change_mm=(edge[-1]-edge0[-1])*1000,permanent_shortening_mm=(mat.permanent+mat.extra_collapse).sum()*c.dz*1000,pore_shortening_mm=mat.permanent.sum()*c.dz*1000,lens_shortening_mm=mat.extra_collapse.sum()*c.dz*1000,ice_mm=a['I'].sum()*c.dz*1000,segregated_mm=mat.lens.sum()*c.dz*1000,pore_ice_mm=a['pore_I'].sum()*c.dz*1000,opening_mm=mat.lens.sum()*c.dz*1000*1000/RHO_I,grown_mm=mat.grown.sum()*c.dz*1000,lens_melted_mm=mat.lens_melted.sum()*c.dz*1000,matrix_height_change_mm=(a['matrix_J'].sum()*c.dz-edge0[-1])*1000,enthalpy_J_m2=a['H'].sum()*c.dz,cumulative_melt_mm=mat.melted.sum()*c.dz*1000,water_mm=a['W'].sum()*c.dz*1000,min_air=a['f'][:,3].min(),max_stress_error_pa=abs(a['stress']-law.load_pa).max(),max_abs_strain=abs(a['e']).max(),max_history_error=abs(mat.permanent-collapse.coefficient*mat.melted).max()))
        for j in range(n):profile.append(dict(case=name,cells=n,phase=phase,time_s=ti,X_m=c.z[j],z_m=z[j],T_C=tt[j],head_m=hh[j],W_ref=a['W'][j],liquid_ref=a['L'][j],ice_ref=a['I'][j],pore_ice_ref=a['pore_I'][j],segregated_ref=mat.lens[j],grown_ref=mat.grown[j],lens_melted_ref=mat.lens_melted[j],matrix_J=a['matrix_J'][j],matrix_W=a['matrix_W'][j],plastic=mat.permanent[j]+mat.extra_collapse[j],pore_plastic=mat.permanent[j],lens_plastic=mat.extra_collapse[j],pw_pa=pdg['pw_pa'][j],pi_pa=pdg['pi_pa'][j],candidate_effective_pa=pdg['candidate_effective_pa'][j],lens_margin_pa=pdg['lens_margin_pa'][j],clapeyron_residual_J_kg=pdg['clapeyron_residual_J_kg'][j],melted=mat.melted[j],peak_ice=mat.peak_ice[j],strain=a['e'][j],porosity=a['n'][j],J=a['J'][j],solid=a['f'][j,0],liquid=a['f'][j,1],ice_volume=a['f'][j,2],air=a['f'][j,3],stress_pa=a['stress'][j]))
    record('initial',0,h,t,c.soil)
    for k in range(cycles):
        for phase,temp,end in [('freeze',-3.,1800.),('thaw',2.,3600.)]:
            label=f'{phase}{k+1}';bottom=OpenBoundary(2,'flux',water_flux=1e-7) if name=='drain50' and phase=='thaw' else (OpenBoundary(2,'head',head=float(h0[-1]),inflow_temperature=2) if opened else OpenBoundary(2));b=(OpenBoundary(temp),bottom);status,p,tr,bd=integrate(c,h,t,end,b,ctl,checkpoints=(300,900,1800));bud+=bd;trace.extend(dict(case=name,phase=label,**{**x,'time_start_s':x['time_start_s']+offset,'time_end_s':x.get('time_end_s',np.nan)+offset}) for x in tr)
            for ti,h,t,mat in p:record(label,offset+ti,h,t,mat)
            offset+=status['elapsed_s']
            if status['status']!='ok':break
        if status['status']!='ok':break
    sums={k:sum(d[k] for d in bud) for k in ('water_change_m','water_boundary_m','energy_change_J_m2','energy_boundary_J_m2')};r=dict(case=name,sp=sp,integrated_fringe=integrated,lens_collapse_fraction=collapse_fraction,resistance_s=resistance,freeze_lens_mm=next((x['segregated_mm'] for x in rows if x['time_s']==1800),np.nan),freeze_height_mm=next((x['height_change_mm'] for x in rows if x['time_s']==1800),np.nan),max_transfer_water_error=max((x['transfer_water_error'] for x in bud),default=0),max_transfer_energy_error=max((x['transfer_energy_error'] for x in bud),default=0),direct_water_residual_m=(rows[-1]['water_mm']-rows[0]['water_mm'])/1000-sums['water_boundary_m'],direct_energy_residual_J_m2=rows[-1]['enthalpy_J_m2']-rows[0]['enthalpy_J_m2']-sums['energy_boundary_J_m2'],cells=n,load_kpa=load,initial_water_parameter=water,opened=opened,cycles=cycles,slope_pct=slope,ice_scale=scale,coefficient=collapse.coefficient,strict=strict,**status,elapsed_total_s=offset,accepted=sum(x['accepted'] for x in trace),rejected=sum(not x['accepted'] for x in trace),**sums,water_residual_m=sums['water_change_m']-sums['water_boundary_m'],energy_residual_J_m2=sums['energy_change_J_m2']-sums['energy_boundary_J_m2'],relative_energy_residual=abs(sums['energy_change_J_m2']-sums['energy_boundary_J_m2'])/max(1,sum(abs(x['energy_boundary_J_m2']) for x in bud)),**{f'final_{k}':v for k,v in rows[-1].items() if k not in ('case','cells','phase','time_s')});return r,rows,profile,trace


def independent(out):
    rows=[];sg=SegregationLaw();G=100.;length=.04;dt=1800.;load=50000.;exact=sg.effective_sp(load)*G*dt
    for n in (5,10,20,40,80):
        edges=np.linspace(0,length,n+1);z=(edges[:-1]+edges[1:])/2
        for shift in (-2.13,-1.73,-1.23):
            t=shift+G*z;old=sg.growth_rate(t,G,1.,load).sum()*length/n*dt;new=fringe_integral(t,z,edges,(shift,shift+G*length),sg,load).sum()*dt
            rows.append(dict(cells=n,top_C=shift,exact_mm=exact*1000,midpoint_mm=old*1000,integrated_mm=new*1000,midpoint_rel_error=abs(old-exact)/exact,integrated_rel_error=abs(new-exact)/exact))
    pd.DataFrame(rows).to_csv(out/'fringe_analytic.csv',index=False)
    sat=[saturated_cell(T,x,rigid=rigid,modulus_pa=M) for T in (-.1,-.5,-1.) for x in (.01,.1,.25,.5) for rigid,M in ((False,5e6),(False,50e6),(True,5e6))]
    pd.DataFrame(sat).to_csv(out/'saturated_cell.csv',index=False)

def main(out,workers):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);independent(out);df,sha=slopes();m=float(df.slope_pct.median());df.to_csv(out/'d002_slopes.csv',index=False)
    cases=[(name,n,50,.25,True,1,m,.2,False,True,2e-10,integ,frac,r) for name,n,integ,frac,r in [('midpoint20',20,False,0,0),('integrated20',20,True,0,0),('integrated40',40,True,0,0),('collapse20',20,True,.5,0),('resistance20',20,True,0,1e8)]]
    scores=[];hist=[];prof=[];tr=[]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for r,h,p,t in ex.map(trial,cases):
            scores.append(r);hist+=h;prof+=p;tr+=t;print(r['case'],r['status'],r['freeze_lens_mm'],r['freeze_height_mm'],r['final_permanent_shortening_mm'],flush=True)
            for name,data in [('multiphase_scores',scores),('multiphase_history',hist),('multiphase_profiles',prof),('multiphase_trace',tr)]:pd.DataFrame(data).to_csv(out/(name+'.csv'),index=False)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--out',required=True);a.add_argument('--workers',type=int,default=4);v=a.parse_args();main(v.out,v.workers)
