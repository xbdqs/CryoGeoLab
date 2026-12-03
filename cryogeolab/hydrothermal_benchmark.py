"""Synthetic verification and D008 conditional reconstruction; no calibration."""
import argparse, hashlib, io, json, re, shutil, tempfile, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from dataclasses import replace
from .hydrothermal1d import Soil,Column,Boundary

def budget(diag):
    d=pd.DataFrame(diag); w=d.water_change_m-d.water_boundary_m;e=d.energy_change_J_m2-d.energy_boundary_J_m2
    return dict(water_residual_m=float(w.sum()),energy_residual_J_m2=float(e.sum()),max_water_step_m=float(w.abs().max()),max_energy_step_J_m2=float(e.abs().max()),relative_energy_residual=float(abs(e.sum())/max(1,d.energy_boundary_J_m2.abs().sum())),max_iterations=int(d.iterations.max()),accepted_steps=int(d.steps.sum()))

def controlled():
    scores=[]; profiles=[]; histories=[]
    for n,dt in [(20,3600),(40,1800),(80,900)]:
        for name,soil in [('coupled',Soil()),('no_ice_impedance',Soil(impedance=0)),('no_water_flow',Soil(ks=0))]:
            c=Column(.3,n,soil);times=np.arange(0,48*3600+1,dt);W,T,D=c.integrate(np.full(n,.25),np.full(n,2.),times,[Boundary(-3)]*len(times),[Boundary(2)]*len(times)); L,I,*_=soil.state(W[-1],T[-1]); d=budget(D)
            scores.append(dict(case=name,cells=n,dt_s=dt,upper_water_change_mm=float(np.sum((W[-1,:n//2]-.25))*c.dz*1000),min_T_C=float(T[-1].min()),max_total_water=float(W[-1].max()),ice_equiv_mm=float(I.sum()*c.dz*1000),**d))
            profiles.extend(dict(case=name,cells=n,depth_m=z,temperature_C=t,total_water=w,liquid_water=l,ice_equiv=i) for z,t,w,l,i in zip(c.z,T[-1],W[-1],L,I))
            if n==40:
                for j,tm in enumerate(times): histories.append(dict(case=name,hour=tm/3600,upper_water_change_mm=float(np.sum(W[j,:n//2]-.25)*c.dz*1000),mean_temperature_C=float(T[j].mean())))
    return pd.DataFrame(scores),pd.DataFrame(profiles),pd.DataFrame(histories)

def read_regions(raw):
    path=next((Path(raw)/'D008_TibetObs').glob('*.zip'))
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(8*1024*1024),b''):h.update(chunk)
    with tempfile.TemporaryDirectory() as tmp,zipfile.ZipFile(path) as z:
        p=Path(tmp)/'nested.zip'
        with z.open('upload data.zip') as a,p.open('wb') as b:shutil.copyfileobj(a,b)
        with zipfile.ZipFile(p) as zz:
            for site in ('Maqu','Shiquanhe'):
                a=pd.read_excel(io.BytesIO(zz.read(f'Long-term upscaled data/{site}.xlsx')),sheet_name='daily',header=None)
                dates=pd.to_datetime(a.iloc[2:,0]); depths=[float(re.search(r'([\d.]+)\s*cm',str(a.iloc[0,j])).group(1))/100 for j in range(1,a.shape[1],2)]
                w=a.iloc[2:,1::2].apply(pd.to_numeric,errors='coerce').to_numpy(); t=a.iloc[2:,2::2].apply(pd.to_numeric,errors='coerce').to_numpy()
                yield site,dates.to_numpy(),np.array(depths),w,t,h.hexdigest()

def pick(d,w,t,days=45):
    for i in range(len(d)-days+1):
        s=slice(i,i+days);a=w[s];b=t[s]
        if np.isfinite(a).all() and np.isfinite(b).all() and (a>=0).all() and (a<1).all() and (b[0]>1).all() and (b[:,0]<-.5).sum()>=5 and (b[:,1:-1]<0).any() and np.all(np.diff(d[s])==np.timedelta64(1,'D')):return s
    raise ValueError('no qualifying period')

def field(raw):
    scores=[];pred=[];aud=[]
    for site,dates,z,w,t,digest in read_regions(raw):
        s=pick(dates,w,t);d=dates[s];w=w[s];t=t[s]; n=24; length=z[-1]-z[0]
        soil=Soil(residual=.005,saturated=.65 if site=='Maqu' else .45,alpha=2.,n=1.6,ks=1e-7,capacity=2e6,conductivity=1.5)
        aud.append(dict(region=site,start=str(d[0])[:10],end=str(d[-1])[:10],days=len(d),depths_m=';'.join(map(str,z)),source_sha256=digest,role='regional_upscaled_daily',**soil.__dict__))
        print('D008',site,str(d[0])[:10],str(d[-1])[:10],flush=True)
        times=np.arange(len(d))*86400;top=[Boundary(v) for v in t[:,0]];bot=[Boundary(v) for v in t[:,-1]]
        for model,ss in [('closed_coupled',soil),('fixed_water',replace(soil,ks=0))]:
            c=Column(length,n,ss);zz=c.z+z[0];w0=np.interp(zz,z,w[0]);t0=np.interp(zz,z,t[0]);W,T,D=c.integrate(w0,t0,times,top,bot,substeps=4);L,I,*_=ss.state(W,T)
            for j,dep in enumerate(z[1:-1],1):
                pt=np.array([np.interp(dep,zz,row) for row in T]);pl=np.array([np.interp(dep,zz,row) for row in L]);pw=np.array([np.interp(dep,zz,row) for row in W]);f=t[:,j]<0
                scores.append(dict(region=site,model=model,depth_m=dep,temperature_rmse_C=float(np.sqrt(np.mean((pt[1:]-t[1:,j])**2))),apparent_moisture_rmse=float(np.sqrt(np.mean((pl[1:]-w[1:,j])**2))),cold_days=int(f[1:].sum()),**budget(D)))
                pred.extend(dict(region=site,model=model,date=str(day)[:10],depth_m=dep,observed_temperature_C=ot,pred_temperature_C=p,observed_sensor_moisture=ow,pred_liquid_water=l,pred_total_water=ww,initial=(k==0)) for k,(day,ot,p,ow,l,ww) in enumerate(zip(d,t[:,j],pt,w[:,j],pl,pw)))
    return pd.DataFrame(scores),pd.DataFrame(pred),pd.DataFrame(aud)

def main(raw,out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    a,b,c=controlled();a.to_csv(out/'controlled_scores.csv',index=False);b.to_csv(out/'controlled_profiles.csv',index=False);c.to_csv(out/'controlled_histories.csv',index=False)
    print(a.to_string(index=False),flush=True)
    f,p,i=field(raw);f.to_csv(out/'field_scores.csv',index=False);p.to_csv(out/'field_predictions.csv',index=False);i.to_csv(out/'field_inputs.csv',index=False)
    s={'version':'0.8.0','controlled_cases':len(a),'field_regions':int(i.region.nunique()),'field_scores':f.groupby('model')[['temperature_rmse_C','apparent_moisture_rmse']].mean().to_dict('index'),'max_controlled_water_residual_m':float(a.water_residual_m.abs().max()),'max_controlled_relative_energy_residual':float(a.relative_energy_residual.max())}
    (out/'summary_v080.json').write_text(json.dumps(s,indent=2),encoding='utf8');print(json.dumps(s,indent=2),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--raw',required=True);p.add_argument('--out',required=True);a=p.parse_args();main(a.raw,a.out)
