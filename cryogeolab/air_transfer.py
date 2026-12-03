"""Test 4 early selection -> Test 3 retrospective transfer, no Test 3 fitting.
Plate temperature and warm circulation proxy from headerless Temperature 3.csv.
Column assignment inferred from published Fig.15(a), not metadata headers.
"""
import argparse,zipfile,hashlib,json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from .retained_air1d import RetainedAirSoil
from .coupled_ice1d import CoupledIceColumn,IceOptions,Boundary
from .coupled_ice_benchmark import rmse
ROOT=Path(__file__).resolve().parents[1]

def prepare(raw,out):
    with zipfile.ZipFile(raw) as z:
        data=z.read('Temperature 3.csv');import io
        a=pd.read_csv(io.BytesIO(data),header=None).apply(pd.to_numeric,errors='coerce').dropna();a=a.groupby(0).mean().sort_index()
    t=np.arange(0,1701,5.);v=pd.DataFrame({'time_min':t,'cold_plate_C':np.interp(t,a.index,a[1]),'warm_in_C':np.interp(t,a.index,a[3]),'warm_out_C':np.interp(t,a.index,a[4])});v.to_csv(out,index=False)
    return hashlib.sha256(data).hexdigest()

def execute(job):
    name,mode,bottom,raw,obs=job;n=20;c=CoupledIceColumn(.1,n,RetainedAirSoil(modulus=100e6),IceOptions(.5,2e-10));t=raw.time_min.to_numpy();top=raw.cold_plate_C.to_numpy();bot=raw[['warm_in_C','warm_out_C']].mean(axis=1).to_numpy() if bottom=='mean' else np.full(len(t),2.)
    def bd(s):return Boundary(float(np.interp(s/60,t,top))),Boundary(float(np.interp(s/60,t,bot)),0.)
    t0=np.interp((np.arange(n)+.5)/n,[0,1],[top[0],bot[0]]);t0=np.maximum(t0,.05) if mode=='warm' else t0
    # Test3 lacks internal initial temperature profile. Both interpolations are scenarios.
    outs=sorted(set(np.arange(0,1701,10.)*60)|{250*60,750*60,1250*60});
    try:
        r,p=c.integrate(0,t0,1700*60,120,bd,outs);r=pd.DataFrame(r);p=pd.DataFrame(p);r['case']=name;p['case']=name
        print(name,'OK',r.iloc[-1].heave_mm,flush=True);return name,r,p,''
    except (ValueError,RuntimeError) as e:return name,None,None,str(e)

def run(out,obs,boundary,workers):
    out=Path(out);obs=Path(obs);raw=pd.read_csv(boundary);h=pd.read_csv(obs/'heave_transfer_predictions.csv');h=h[(h.train_test==4)&(h.heldout_test==3)&(h.time_min<=1700)];a=pd.read_csv(obs/'profiles_long.csv');a=a[(a.test==3)&(a.stage=='Freezing')&a.interior&a.time_min.between(250,1700)]
    # warm is selected using Test4 early score; baseline and boundary proxy sensitivity are prespecified contrasts.
    jobs=[('transfer_warm','warm','mean',raw,obs),('transfer_base','original','mean',raw,obs),('transfer_warm_fixed2','warm','fixed',raw,obs)]
    with ProcessPoolExecutor(max_workers=workers) as pool: results=list(pool.map(execute,jobs))
    histories=[];scores=[];pred=[];heave=[];fail=[]
    for name,r,p,error in results:
        if error:fail.append(dict(case=name,error=error));continue
        histories.append(r);hp=np.interp(h.time_min*60,r.time_s,r.heave_mm)
        for i,(_,row) in enumerate(h.iterrows()):heave.append(dict(case=name,time_min=row.time_min,obs_mm=row.observed_mm,pred_mm=hp[i],empirical_mm=row.predicted_mm))
        for tt,g in a.groupby('time_min'):
            pp=p[p.time_s==tt*60];height=pp.J.sum()*.1/20;z=(height-pp.depth_m)*1000;theta=100*pp.vl/pp.J;order=np.argsort(z);pr=np.interp(g.elevation_mm,z.iloc[order],theta.iloc[order]);
            for zz,oo,prr in zip(g.elevation_mm,g.theta_pct,pr):pred.append(dict(case=name,time_min=tt,elevation_mm=zz,obs_theta_pct=oo,pred_theta_pct=prr))
        pp=pd.DataFrame([x for x in pred if x['case']==name]);
        for regime,lo,hi in [('early',0,600),('later',600,1700)]:
            hs=(h.time_min>lo)&(h.time_min<=hi);s=pp[(pp.time_min>lo)&(pp.time_min<=hi)];scores.append(dict(case=name,regime=regime,heave_rmse_mm=rmse(hp[hs],h.observed_mm[hs]),empirical_rmse_mm=rmse(h.predicted_mm[hs],h.observed_mm[hs]),water_profile_rmse_pp=rmse(s.pred_theta_pct,s.obs_theta_pct),profile_points=len(s),final_heave_mm=r.heave_mm.iloc[-1],mass_residual=float(abs(r.mass_residual_kg_m2).max()),heat_residual=float(abs(r.heat_residual_J_m2).max())))
    for name,df in [('transfer_scores',pd.DataFrame(scores)),('transfer_heave',pd.DataFrame(heave)),('transfer_profiles',pd.DataFrame(pred)),('transfer_history',pd.concat(histories)),('transfer_failures',pd.DataFrame(fail,columns=['case','error']))]:df.to_csv(out/(name+'.csv'),index=False)
    print(pd.DataFrame(scores).to_string(index=False));assert len(histories)==3 and all(abs(r.mass_residual_kg_m2).max()<1e-6 and abs(r.heat_residual_J_m2).max()<.2 for r in histories)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--observations',default=str(ROOT/'results/v0931'));p.add_argument('--boundary',default=str(ROOT/'results/v0935_inputs/test3_boundary.csv'));p.add_argument('--workers',type=int,default=4);p.add_argument('--raw');a=p.parse_args();
    if a.raw: print('raw Temperature 3.csv SHA256',prepare(a.raw,Path(a.boundary)))
    run(a.out,a.observations,a.boundary,a.workers)
