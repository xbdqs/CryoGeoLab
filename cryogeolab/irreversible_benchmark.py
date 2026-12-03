import argparse,json,hashlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from .dynamic_benchmark import setup
from .mechanical1d import MechanicalLaw
from .mechanical_adaptive import MechanicalControl
from .irreversible1d import CollapseLaw,HistoryColumn,integrate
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
    name,n,load,water,opened,cycles,slope,scale,strict,enabled=task
    s=setup('dynamic');length=.04;h0=np.full(n,float(s.from_water(water)));t0=np.full(n,2.);law=MechanicalLaw(modulus_pa=5e6,load_pa=load*1000);collapse=CollapseLaw(slope,load,scale,enabled);c=HistoryColumn(length,n,s,law,h0,collapse,gravity=False);c.soil.initialize(h0,t0);h,t=h0.copy(),t0.copy();initial=c.soil.state(h,t);_,edge0=c.geometry(initial);ctl=MechanicalControl(min_dt=.001,water=.0005 if strict else .001,ice=.0005 if strict else .001,temperature=.01 if strict else .02,strain=.000125 if strict else .00025,front=.0005 if strict else .001)
    rows=[];profile=[];trace=[];bud=[];offset=0.;status={'status':'ok','message':''}
    def record(phase,ti,hh,tt,mat):
        a=mat.state(hh,tt);z,edge=c.geometry(a);rows.append(dict(case=name,cells=n,phase=phase,time_s=ti,height_change_mm=(edge[-1]-edge0[-1])*1000,permanent_shortening_mm=mat.permanent.sum()*c.dz*1000,ice_mm=a['I'].sum()*c.dz*1000,cumulative_melt_mm=mat.melted.sum()*c.dz*1000,water_mm=a['W'].sum()*c.dz*1000,min_air=a['f'][:,3].min(),max_stress_error_pa=abs(a['stress']-law.load_pa).max(),max_abs_strain=abs(a['e']).max(),max_history_error=abs(mat.permanent-collapse.coefficient*mat.melted).max()))
        for j in range(n):profile.append(dict(case=name,cells=n,phase=phase,time_s=ti,X_m=c.z[j],z_m=z[j],T_C=tt[j],head_m=hh[j],W_ref=a['W'][j],liquid_ref=a['L'][j],ice_ref=a['I'][j],plastic=mat.permanent[j],melted=mat.melted[j],peak_ice=mat.peak_ice[j],strain=a['e'][j],porosity=a['n'][j],J=a['J'][j],solid=a['f'][j,0],liquid=a['f'][j,1],ice_volume=a['f'][j,2],air=a['f'][j,3],stress_pa=a['stress'][j]))
    record('initial',0,h,t,c.soil)
    for k in range(cycles):
        for phase,temp,end in [('freeze',-3.,1800.),('thaw',2.,3600.)]:
            label=f'{phase}{k+1}';bottom=OpenBoundary(2,'flux',water_flux=1e-7) if name=='drain50' and phase=='thaw' else (OpenBoundary(2,'head',head=float(h0[-1]),inflow_temperature=2) if opened else OpenBoundary(2));b=(OpenBoundary(temp),bottom);status,p,tr,bd=integrate(c,h,t,end,b,ctl,checkpoints=(900,1800));bud+=bd;trace.extend(dict(case=name,phase=label,**{**x,'time_start_s':x['time_start_s']+offset,'time_end_s':x.get('time_end_s',np.nan)+offset}) for x in tr)
            for ti,h,t,mat in p:record(label,offset+ti,h,t,mat)
            offset+=status['elapsed_s']
            if status['status']!='ok':break
        if status['status']!='ok':break
    sums={k:sum(d[k] for d in bud) for k in ('water_change_m','water_boundary_m','energy_change_J_m2','energy_boundary_J_m2')};r=dict(case=name,cells=n,load_kpa=load,initial_water_parameter=water,opened=opened,cycles=cycles,slope_pct=slope,ice_scale=scale,coefficient=collapse.coefficient,strict=strict,**status,elapsed_total_s=offset,accepted=sum(x['accepted'] for x in trace),rejected=sum(not x['accepted'] for x in trace),**sums,water_residual_m=sums['water_change_m']-sums['water_boundary_m'],energy_residual_J_m2=sums['energy_change_J_m2']-sums['energy_boundary_J_m2'],relative_energy_residual=abs(sums['energy_change_J_m2']-sums['energy_boundary_J_m2'])/max(1,sum(abs(x['energy_boundary_J_m2']) for x in bud)),**{f'final_{k}':v for k,v in rows[-1].items() if k not in ('case','cells','phase','time_s')});return r,rows,profile,trace

def main(out,workers):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);df,sha=slopes();df.to_csv(out/'d002_slopes.csv',index=False);q=df.slope_pct.quantile([.25,.5,.75]);m=float(q.loc[.5]);print('D002',len(df),q.to_dict(),flush=True)
    cases=[('reversible',20,50,.25,False,1,m,.2,False,False),('load25',20,25,.25,False,1,m,.2,False,True),('load50',20,50,.25,False,1,m,.2,False,True),('load100',20,100,.25,False,1,m,.2,False,True),('open50',20,50,.25,True,1,m,.2,False,True),('wet50',20,50,.30,True,1,m,.2,False,True),('repeat50',20,50,.25,False,2,m,.2,False,True),('fine50',40,50,.25,False,1,m,.2,False,True),('strict50',20,50,.25,False,1,m,.2,True,True),('low_slope50',20,50,.25,False,1,float(q.loc[.25]),.2,False,True),('high_slope50',20,50,.25,False,1,float(q.loc[.75]),.2,False,True),('drain50',20,50,.25,False,1,m,.2,False,True)]
    scores=[];hist=[];prof=[];tr=[]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for r,h,p,t in ex.map(trial,cases):scores.append(r);hist+=h;prof+=p;tr+=t;print(r['case'],r['status'],r['final_height_change_mm'],r['final_permanent_shortening_mm'],flush=True)
    for name,data in [('irreversible_scores',scores),('irreversible_history',hist),('irreversible_profiles',prof),('irreversible_trace',tr)]:pd.DataFrame(data).to_csv(out/(name+'.csv'),index=False)
    d=pd.DataFrame(scores);p=pd.DataFrame(prof);h=pd.DataFrame(hist);t=pd.DataFrame(tr);summ=dict(cases=len(d),success=int(d.status.eq('ok').sum()),D002_n=len(df),D002_sources=int(df.source_id.nunique()),D002_sha256=sha,slope_quantiles={str(k):float(v) for k,v in q.items()},source_equal_median=float(df.groupby('source_id').slope_pct.median().median()),profiles=len(p),accepted=int(t.accepted.sum()),rejected=int((~t.accepted).sum()),max_accepted_error=float(t.loc[t.accepted,'error_ratio'].max()),max_water_residual_m=float(d.water_residual_m.abs().max()),max_energy_relative=float(d.relative_energy_residual.max()),max_volume_closure=float(abs(p[['solid','liquid','ice_volume','air']].sum(axis=1)-1).max()),max_stress_error_pa=float(h.max_stress_error_pa.max()),max_history_error=float(h.max_history_error.max()),min_air=float(p.air.min()));(out/'summary_v091.json').write_text(json.dumps(summ,indent=2));print(summ,flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--out',required=True);a.add_argument('--workers',type=int,default=4);v=a.parse_args();main(v.out,v.workers)
