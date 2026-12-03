"""Fixed-parameter numerical refinement and measured-shape SFCC scenario."""
from pathlib import Path
import argparse, hashlib, json
import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator
from .heat1d import HeatColumn,TabulatedPhaseLaw
from .heat_benchmark import select_cases,simulate
from .thermal import RHO_W,L_F

def sfcc(raw,out):
    path=Path(raw)/'D001_SFCC/SFCCData.csv'; a=pd.read_csv(path,low_memory=False); profiles=[]; scores=[]; shapes=[]; cold=-10.; warm=-.2; latent=RHO_W*L_F*.08
    for cid in (1,3,5):
        b=a[(a['index']==cid)&a.temperature.between(-20,-.05)&a.volumetric_water_content.between(0,1)].copy();b['bin']=np.floor(np.log10(-b.temperature)*10+1e-10).astype(int)
        b=b.groupby('bin')[['temperature','volumetric_water_content']].median().sort_values('temperature');t=b.temperature.to_numpy();w=b.volumetric_water_content.to_numpy();assert t[0]<=cold<warm<=t[-1] and np.all(np.diff(w)>=0)
        p=PchipInterpolator(t,w,extrapolate=False); t=np.r_[cold,t[(t>cold)&(t<warm)],warm]; f=(p(t)-p(cold))/(p(warm)-p(cold)); f[0]=0.;f[-1]=1.
        law=TabulatedPhaseLaw(t,f,2e6,latent); m=HeatColumn(1,80,1.5,law);times=np.linspace(0,172800,321); y,d=m.integrate(np.full(m.n,warm),times,np.full(len(times),cold),None)
        for x,v in zip(m.z,y[-1]):profiles.append((cid,x,v,law.fraction(v)))
        for x,v in zip(t,f):shapes.append((cid,x,v))
        scores.append(dict(curve_id=cid,normalized_temperature_min=cold,normalized_temperature_max=warm,assumed_latent_J_m3=latent,temperature_at_0p2m_C=float(np.interp(.2,m.z,y[-1])),temperature_at_0p5m_C=float(np.interp(.5,m.z,y[-1])),**d))
    pd.DataFrame(profiles,columns=['curve_id','depth_m','temperature_C','liquid_fraction_normalized']).to_csv(out/'sfcc_scenario_profiles.csv',index=False);pd.DataFrame(shapes,columns=['curve_id','temperature_C','liquid_fraction_normalized']).to_csv(out/'sfcc_scenario_shapes.csv',index=False);pd.DataFrame(scores).to_csv(out/'sfcc_scenario_scores.csv',index=False)
    (out/'sfcc_input_hash.json').write_text(json.dumps({'file':path.name,'sha256':hashlib.file_digest(path.open('rb'),'sha256').hexdigest()},indent=2))

def refinement(raw,out):
    scores=pd.read_csv(out/'field_scores.csv'); pred=pd.read_csv(out/'field_predictions.csv');rows=[]
    path=Path(raw)/'D010_CanadaGroundTemperature/individual_csv.zip'
    for site,depths,b in select_cases(path,scores.site.nunique()):
        for model in ('heat_constant','heat_phase'):
            row=scores[(scores.site==site)&(scores.model==model)].iloc[0]; target=b.index.year==row.test_year; base=pred[(pred.site==site)&(pred.model==model)].predicted_C.to_numpy(); y,d=simulate(b,depths,row.alpha_m2_s,row.latent_J_m3,n=40,substeps=2); q=y[target]; rows.append(dict(site=site,model=model,base_rmse_C=row.rmse_C,refined_rmse_C=np.sqrt(np.mean((q-b.iloc[target,1])**2)),refinement_prediction_rmse_C=np.sqrt(np.mean((q-base)**2)),**d))
    pd.DataFrame(rows).to_csv(out/'field_refinement.csv',index=False)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--raw',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();sfcc(a.raw,a.out);refinement(a.raw,a.out)
