import argparse,json,hashlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from .dynamic_benchmark import setup
from .mechanical1d import MechanicalLaw
from .mechanical_adaptive import MechanicalControl
from .irreversible1d import CollapseLaw
from .segregation1d import SegregationColumn,SegregationLaw,integrate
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
    name,n,load,water,opened,cycles,slope,scale,strict,enabled,sp=task
    s=setup('dynamic');length=.04;h0=np.full(n,float(s.from_water(water)));t0=np.full(n,2.);law=MechanicalLaw(modulus_pa=5e6,load_pa=load*1000);collapse=CollapseLaw(slope,load,scale,enabled);c=SegregationColumn(length,n,s,law,h0,collapse,SegregationLaw(sp=sp),gravity=False);c.soil.initialize(h0,t0);h,t=h0.copy(),t0.copy();initial=c.soil.state(h,t);_,edge0=c.geometry(initial);ctl=MechanicalControl(min_dt=.001,max_dt=120.,water=.0005 if strict else .001,ice=.00025 if strict else .001,temperature=.005 if strict else .02,strain=.000125 if strict else .00025,front=.0005 if strict else .001)
    rows=[];profile=[];trace=[];bud=[];offset=0.;status={'status':'ok','message':''}
    def record(phase,ti,hh,tt,mat):
        a=mat.state(hh,tt);z,edge=c.geometry(a);rows.append(dict(case=name,cells=n,phase=phase,time_s=ti,height_change_mm=(edge[-1]-edge0[-1])*1000,permanent_shortening_mm=mat.permanent.sum()*c.dz*1000,ice_mm=a['I'].sum()*c.dz*1000,segregated_mm=mat.lens.sum()*c.dz*1000,pore_ice_mm=a['pore_I'].sum()*c.dz*1000,opening_mm=mat.lens.sum()*c.dz*1000*1000/RHO_I,grown_mm=mat.grown.sum()*c.dz*1000,lens_melted_mm=mat.lens_melted.sum()*c.dz*1000,matrix_height_change_mm=(a['matrix_J'].sum()*c.dz-edge0[-1])*1000,enthalpy_J_m2=a['H'].sum()*c.dz,cumulative_melt_mm=mat.melted.sum()*c.dz*1000,water_mm=a['W'].sum()*c.dz*1000,min_air=a['f'][:,3].min(),max_stress_error_pa=abs(a['stress']-law.load_pa).max(),max_abs_strain=abs(a['e']).max(),max_history_error=abs(mat.permanent-collapse.coefficient*mat.melted).max()))
        for j in range(n):profile.append(dict(case=name,cells=n,phase=phase,time_s=ti,X_m=c.z[j],z_m=z[j],T_C=tt[j],head_m=hh[j],W_ref=a['W'][j],liquid_ref=a['L'][j],ice_ref=a['I'][j],pore_ice_ref=a['pore_I'][j],segregated_ref=mat.lens[j],grown_ref=mat.grown[j],lens_melted_ref=mat.lens_melted[j],matrix_J=a['matrix_J'][j],matrix_W=a['matrix_W'][j],plastic=mat.permanent[j],melted=mat.melted[j],peak_ice=mat.peak_ice[j],strain=a['e'][j],porosity=a['n'][j],J=a['J'][j],solid=a['f'][j,0],liquid=a['f'][j,1],ice_volume=a['f'][j,2],air=a['f'][j,3],stress_pa=a['stress'][j]))
    record('initial',0,h,t,c.soil)
    for k in range(cycles):
        for phase,temp,end in [('freeze',-3.,1800.),('thaw',2.,3600.)]:
            label=f'{phase}{k+1}';bottom=OpenBoundary(2,'flux',water_flux=1e-7) if name=='drain50' and phase=='thaw' else (OpenBoundary(2,'head',head=float(h0[-1]),inflow_temperature=2) if opened else OpenBoundary(2));b=(OpenBoundary(temp),bottom);status,p,tr,bd=integrate(c,h,t,end,b,ctl,checkpoints=(300,900,1800));bud+=bd;trace.extend(dict(case=name,phase=label,**{**x,'time_start_s':x['time_start_s']+offset,'time_end_s':x.get('time_end_s',np.nan)+offset}) for x in tr)
            for ti,h,t,mat in p:record(label,offset+ti,h,t,mat)
            offset+=status['elapsed_s']
            if status['status']!='ok':break
        if status['status']!='ok':break
    sums={k:sum(d[k] for d in bud) for k in ('water_change_m','water_boundary_m','energy_change_J_m2','energy_boundary_J_m2')};r=dict(case=name,sp=sp,freeze_lens_mm=next((x['segregated_mm'] for x in rows if x['time_s']==1800),np.nan),freeze_height_mm=next((x['height_change_mm'] for x in rows if x['time_s']==1800),np.nan),max_transfer_water_error=max((x['transfer_water_error'] for x in bud),default=0),max_transfer_energy_error=max((x['transfer_energy_error'] for x in bud),default=0),direct_water_residual_m=(rows[-1]['water_mm']-rows[0]['water_mm'])/1000-sums['water_boundary_m'],direct_energy_residual_J_m2=rows[-1]['enthalpy_J_m2']-rows[0]['enthalpy_J_m2']-sums['energy_boundary_J_m2'],cells=n,load_kpa=load,initial_water_parameter=water,opened=opened,cycles=cycles,slope_pct=slope,ice_scale=scale,coefficient=collapse.coefficient,strict=strict,**status,elapsed_total_s=offset,accepted=sum(x['accepted'] for x in trace),rejected=sum(not x['accepted'] for x in trace),**sums,water_residual_m=sums['water_change_m']-sums['water_boundary_m'],energy_residual_J_m2=sums['energy_change_J_m2']-sums['energy_boundary_J_m2'],relative_energy_residual=abs(sums['energy_change_J_m2']-sums['energy_boundary_J_m2'])/max(1,sum(abs(x['energy_boundary_J_m2']) for x in bud)),**{f'final_{k}':v for k,v in rows[-1].items() if k not in ('case','cells','phase','time_s')});return r,rows,profile,trace

def main(out,workers):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);df,sha=slopes();df.to_csv(out/'d002_slopes.csv',index=False);q=df.slope_pct.quantile([.25,.5,.75]);m=float(q.loc[.5]);print('D002',len(df),q.to_dict(),flush=True)
    cases=[(name,n,load,w,opened,1,m,.2,strict,True,sp) for name,n,load,w,opened,strict,sp in [
      ('closed_zero',20,50,.25,False,False,0),('open_zero',20,50,.25,True,False,0),('closed_sp',20,50,.25,False,False,2e-10),('open_sp',20,50,.25,True,False,2e-10),('open_low',20,50,.25,True,False,1e-10),('open_high',20,50,.25,True,False,4e-10),('open_load25',20,25,.25,True,False,2e-10),('open_load100',20,100,.25,True,False,2e-10),('open_fine',40,50,.25,True,False,2e-10),('open_strict',20,50,.25,True,True,2e-10),('open_wet',20,50,.30,True,False,2e-10)]]
    scores=[];hist=[];prof=[];tr=[]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for r,h,p,t in ex.map(trial,cases):scores.append(r);hist+=h;prof+=p;tr+=t;print(r['case'],r['status'],r['final_height_change_mm'],r['final_permanent_shortening_mm'],flush=True)
    for name,data in [('segregation_scores',scores),('segregation_history',hist),('segregation_profiles',prof),('segregation_trace',tr)]:pd.DataFrame(data).to_csv(out/(name+'.csv'),index=False)
    d=pd.DataFrame(scores);p=pd.DataFrame(prof);h=pd.DataFrame(hist);t=pd.DataFrame(tr);summ=dict(cases=len(d),success=int(d.status.eq('ok').sum()),D002_n=len(df),D002_sources=int(df.source_id.nunique()),D002_sha256=sha,slope_quantiles={str(k):float(v) for k,v in q.items()},source_equal_median=float(df.groupby('source_id').slope_pct.median().median()),profiles=len(p),accepted=int(t.accepted.sum()),rejected=int((~t.accepted).sum()),max_accepted_error=float(t.loc[t.accepted,'error_ratio'].max()),max_water_residual_m=float(d.water_residual_m.abs().max()),max_energy_relative=float(d.relative_energy_residual.max()),max_volume_closure=float(abs(p[['solid','liquid','ice_volume','air']].sum(axis=1)-1).max()),max_stress_error_pa=float(h.max_stress_error_pa.max()),max_history_error=float(h.max_history_error.max()),min_air=float(p.air.min()),max_lens_ledger_error=float(abs(p.grown_ref-p.lens_melted_ref-p.segregated_ref).max()),max_opening_error=float(abs(p.J-p.matrix_J-1000/RHO_I*p.segregated_ref).max()),max_water_phase_error=float(abs(p.W_ref-p.liquid_ref-p.pore_ice_ref-p.segregated_ref).max()),max_local_transfer_water=float(d.max_transfer_water_error.max()),max_local_transfer_enthalpy=float(d.max_transfer_energy_error.max()));(out/'summary_v092.json').write_text(json.dumps(summ,indent=2));print(summ,flush=True);pd.DataFrame(analytic()).to_csv(out/'sp_analytic.csv',index=False)
def analytic():
    rows=[];law=SegregationLaw();G=100.;length=(law.warm-law.cold)/G;load=50000.;duration=1800.;exact=law.effective_sp(load)*G*duration
    for n in (5,10,20,40,80):
        t=law.cold+G*(np.arange(n)+.5)*length/n
        water=law.growth_rate(t,G,1.,load).sum()*length/n*duration
        rows.append(dict(cells=n,gradient_K_m=G,load_pa=load,water_mm=water*1000,exact_water_mm=exact*1000,relative_error=abs(water-exact)/exact,ice_opening_mm=water*1000*1000/RHO_I))
    return rows
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--out',required=True);a.add_argument('--workers',type=int,default=4);v=a.parse_args();main(v.out,v.workers)
