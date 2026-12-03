"""D012 observational benchmark, not a saturated THM calibration.
Input: user-supplied full Zenodo archive directory or ZIP. All outputs derived.
Paper: Tabbiche et al. (2025), doi:10.1139/cgj-2025-0137, Tables 3–4, Figs 7,11,13–20.
"""
import argparse, hashlib, json, zipfile, io
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.linalg import solve_banded
from scipy.ndimage import median_filter
from .mri_frost_data import FILES

PROFILE_TIMES={1:[0,150,300,450,600,750,900],2:[0,200,400,600,800,1100,1260],3:[0,250,500,750,1000,1250,2708],4:[0,300,600,900,1200,1500,3680]}
SAT_TIMES={1:None,2:None} # retain ordinal columns until saturation figure labels mapped
Z=np.arange(0,101,20)
TEMP_COLS={0:6,20:8,40:7,60:9,80:5,100:1}
WATER_COLS={z:6-z//20 for z in Z}

def digest(b): return hashlib.sha256(b).hexdigest()
def read_source(path):
    path=Path(path)
    if path.is_dir(): return {p.name:p.read_bytes() for p in path.rglob('*.csv')}
    with zipfile.ZipFile(path) as f:
        if f.testzip(): raise ValueError('corrupt archive')
        entries=[n for n in f.namelist() if n.lower().endswith('.csv')]
        if len({Path(n).name for n in entries})!=len(entries): raise ValueError('duplicate CSV basenames')
        return {Path(n).name:f.read(n) for n in entries}
def tidy_time(a):
    return a.groupby(0,sort=True).mean(numeric_only=True).reset_index()
def interp(t,y,x):
    x=np.asarray(x); return np.interp(x,t,y,left=np.nan,right=np.nan)
def rmse(x,y): return float(np.sqrt(np.nanmean((np.asarray(x)-np.asarray(y))**2)))
def crossing(z,v,threshold):
    """Top-connected crossing on ascending z; boundary-censored if all one side."""
    z=np.asarray(z);v=np.asarray(v)-threshold
    if not np.all(np.isfinite(v)): return np.nan
    if v[-1]>0: return 100.0
    for j in range(len(z)-2,-1,-1):
        if v[j]>0 and v[j+1]<=0:
            return float(z[j]+(z[j+1]-z[j])*v[j]/(v[j]-v[j+1]))
    return 0.0

def thermal_cross(z,v): return crossing(z,v,0.)
def heat_model(times,top,bottom,initial,alpha,loss=0.,cells=40,dt=60.):
    """Reduced linear heat model; alpha effective, not intrinsic thermal diffusivity.
    Measured Dirichlet boundaries, optional exchange with assumed 2 C surroundings.
    Backward Euler on uniform finite volume mesh; times in minutes.
    """
    dz=.1/cells; zz=(np.arange(cells)+.5)*dz*1000
    T=np.interp(zz,Z,initial); result=[np.interp(Z,np.r_[0,zz,100],np.r_[bottom[0],T,top[0]])]
    for k in range(1,len(times)):
        span=(times[k]-times[k-1])*60; n=max(1,int(np.ceil(span/dt))); step=span/n;r=alpha*step/dz**2
        ab=np.zeros((3,cells)); ab[0,1:]=-r;ab[2,:-1]=-r;ab[1,:]=1+2*r+loss*step;ab[1,[0,-1]]+=r
        for j in range(1,n+1):
            f=j/n; b=bottom[k-1]*(1-f)+bottom[k]*f;a=top[k-1]*(1-f)+top[k]*f
            rhs=T+loss*step*2.;rhs[0]+=2*r*b;rhs[-1]+=2*r*a;T=solve_banded((1,1),ab,rhs,check_finite=False)
        result.append(np.interp(Z,np.r_[0,zz,100],np.r_[bottom[k],T,top[k]]))
    return np.asarray(result)

def run(source,out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True); files=read_source(source)
    if len(files)!=28: raise ValueError(f'expected full 28 CSV files, found {len(files)}')
    for f,md5 in FILES.items():
        if hashlib.md5(files[f]).hexdigest()!=md5: raise ValueError(f'published MD5 mismatch: {f}')
    d={f:pd.read_csv(io.BytesIO(b),header=None) for f,b in files.items()}
    inv=[]
    for f,a in sorted(d.items()):
        time='Temperature' in f or any(s in f.lower() for s in ['frostheave','frost heave','freezing_front','uptake','front temperature','teta'])
        t=a.iloc[:,1] if 'Test4_Water uptake' in f else a.iloc[:,0]
        inv.append(dict(file=f,rows=len(a),columns=a.shape[1],sha256=digest(files[f]),md5=hashlib.md5(files[f]).hexdigest(),published_md5_verified=f in FILES,coordinate_min=t.min(),coordinate_max=t.max(),duplicates=int(t.duplicated().sum()),backsteps=int((t.diff()<0).sum()) if time else None))
    pd.DataFrame(inv).to_csv(out/'inventory.csv',index=False)
    metadata=[]; profiles=[]; calibration=[]; profilefront=[]; ts=[]; raw={}
    for i in range(1,5):
        key=lambda name:next(f for f in d if f.lower()==name.lower())
        front=tidy_time(d[key(f'Test{i}_freezing_front.csv')]);heave=tidy_time(d[key(f'Test{i}_'+('frostheave' if i==1 else 'Frost heave')+'.csv')]);temp=tidy_time(d[key(f'Temperature'+(' ' if i>=3 else '')+str(i)+'.csv')]);raw[i]=(front,heave,temp)
        metadata.append(dict(test=i,soil='S5' if i<3 else 'S10',silt_pct=5 if i<3 else 10,porosity=.37 if i<3 else .32,dry_density_Mg_m3=1.656 if i<3 else 1.786,height_mm=100,diameter_mm=94,nominal_duration_min=[900,1260,2975,3860][i-1],temperature_end_min=temp[0].max(),heave_end_min=heave[0].max(),mri_front_end_min=front[0].max(),water_uptake_measured=i in (2,4)))
        for kind in ['Freezing']+(['Saturation'] if i<3 else []):
            a=d[key(f'Test{i}_{kind}_water_content_profiles.csv')];m=d[key(f'Test{i}_{kind}_mri_profiles.csv')]
            if not np.array_equal(a[0].values,m[0].values): raise ValueError('coordinate mismatch')
            s=m.iloc[:,1:].map(lambda x:abs(complex(str(x).replace('i','j')))).values;err=a.iloc[:,1:].values-(.006*s-5.3404)
            calibration.append(dict(test=i,stage=kind,values=err.size,max_abs_error_pct=float(abs(err).max())))
            for j in range(7):
                tt=PROFILE_TIMES[i][j] if kind=='Freezing' else np.nan;z=a[0].values;v=a[j+1].values
                for zz,vv,ss in zip(z,v,s[:,j]):profiles.append(dict(test=i,stage=kind,profile=j+1,time_min=tt,elevation_mm=zz,theta_pct=vv,signal_magnitude=ss,nominal_sample=0<=zz<=100,interior=2<=zz<=98,negative=vv<0,above_initial_porosity=vv>100*metadata[-1]['porosity']))
                if kind=='Freezing':
                    ix=np.argsort(z);zz=z[ix];vv=v[ix];mask=(zz>=2)&(zz<=98);zz=zz[mask];vv=vv[mask];sm=median_filter(vv,size=5,mode='nearest')
                    for th in [10,15,20,25]:profilefront.append(dict(test=i,time_min=tt,threshold_pct=th,reconstructed_elevation_mm=crossing(zz,sm,th),published_elevation_mm=float(interp(front[0],front[1],[tt])[0])))
    pd.DataFrame(metadata).to_csv(out/'experiment_metadata.csv',index=False);pd.DataFrame(calibration).to_csv(out/'signal_calibration.csv',index=False)
    pd.DataFrame(profiles).to_csv(out/'profiles_long.csv',index=False);pd.DataFrame(profilefront).to_csv(out/'profile_front_thresholds.csv',index=False)
    # Test 4: map sensor columns by Fig. 17a and verify against Fig. 19 zero crossings.
    temp=raw[4][2];w=tidy_time(d['Test4_teta.csv']);t=np.arange(0,3601,5.);T=np.stack([interp(temp[0],temp[TEMP_COLS[z]],t) for z in Z],axis=1);W=np.stack([interp(w[0],w[WATER_COLS[z]],t) for z in Z],axis=1)
    for k,tt in enumerate(t):
        for j,z in enumerate(Z):ts.append(dict(time_min=tt,elevation_mm=z,temperature_C=T[k,j],theta_pct=W[k,j],regime='stable_boundary' if tt<=1700 else 'unstable_boundary'))
    pd.DataFrame(ts).to_csv(out/'test4_paired.csv',index=False)
    f4=raw[4][0];ref=d['Test4_Freezing front temperature.csv'];fr=[]
    for tt,rr in ref.values:
        v=[float(interp(temp[0],temp[TEMP_COLS[z]],[tt])[0]) for z in Z]
        fr.append(dict(time_min=tt,reported_thermal_elevation_mm=rr,reconstructed_thermal_elevation_mm=thermal_cross(Z,v),mri20_elevation_mm=float(interp(f4[0],f4[1],[tt])[0])))
    pd.DataFrame(fr).to_csv(out/'thermal_front_comparison.csv',index=False)
    fronts=pd.DataFrame(dict(time_min=t,thermal_elevation_mm=[thermal_cross(Z,v) for v in T],mri20_elevation_mm=interp(f4[0],f4[1],t)))
    fronts.to_csv(out/'test4_front_series.csv',index=False)
    warm=[]
    for j,z in enumerate(Z):
        base=np.nanmedian(W[(t>=5)&(t<=30),j]); mask=(t>=0)&(t<=1700)&(T[:,j]>.2)&np.isfinite(W[:,j]);
        if mask.any():
            end=t[mask][-1]; late=mask&(t>=end-30); med=np.nanmedian(W[late,j]); warm.append(dict(elevation_mm=z,baseline_theta_pct=base,last_warm_min=end,last_warm_theta_pct=med,decline_pp=base-med,last_warm_temperature_C=np.median(T[late,j]),warm_points=int(mask.sum())))
    pd.DataFrame(warm).to_csv(out/'warm_water_decline.csv',index=False)
    # Empirical liquid-water response: spatial leave-one-sensor-out within Test 4.
    # The held-out sensor's initial baseline is observed, not its later targets.
    baseline=np.array([np.nanmedian(W[(t>=5)&(t<=30),j]) for j in range(6)])
    ws=[]; wp=[]; valid=(t>30)&(t<=1700)
    for held in range(6):
        others=[j for j in range(6) if j!=held]
        def predict(x,mode):
            r,scale=x[:2]; e=np.exp(-np.maximum(-T,0)/scale)
            if mode=='temperature_time': e=e*np.exp(-np.maximum(t[:,None]-30,0)/x[2])
            return baseline[None,:]*(r+(1-r)*e)
        for mode in ('temperature_only','temperature_time'):
            x0=[.1,.5] if mode=='temperature_only' else [.1,.5,800.]
            lo=[0.,.01] if len(x0)==2 else [0.,.01,10.]; hi=[.8,20.] if len(x0)==2 else [.8,20.,50000.]
            fit=least_squares(lambda x:(predict(x,mode)[valid][:,others]-W[valid][:,others]).ravel(),x0,bounds=(lo,hi));p=predict(fit.x,mode)
            ws.append(dict(model=mode,heldout_elevation_mm=Z[held],residual_fraction=fit.x[0],temperature_scale_C=fit.x[1],time_scale_min=fit.x[2] if len(fit.x)==3 else np.nan,train_rmse_pp=rmse(p[valid][:,others],W[valid][:,others]),heldout_rmse_pp=rmse(p[valid,held],W[valid,held])))
            for time,o,pp in zip(t[valid],W[valid,held],p[valid,held]):wp.append(dict(model=mode,heldout_elevation_mm=Z[held],time_min=time,observed_pct=o,predicted_pct=pp))
    pd.DataFrame(ws).to_csv(out/'water_response_scores.csv',index=False);pd.DataFrame(wp).to_csv(out/'water_response_predictions.csv',index=False)
    # thermal inverse: chronological train 0–600, validate 600–1700, later boundary malfunction separate.
    tt=np.arange(0,3601,5.);obs=T;train=(tt>0)&(tt<=600); scores=[]; preds=[]
    for mode in ('diffusion','diffusion_exchange'):
        def model(x,cells=40,dt=60):return heat_model(tt,T[:,-1],T[:,0],T[0],np.exp(x[0]),0 if len(x)==1 else np.exp(x[1]),cells,dt)
        fit=least_squares(lambda x:(model(x)[train,1:-1]-obs[train,1:-1]).ravel(),np.log([1e-7] if mode=='diffusion' else [1e-7,1e-5]),bounds=(np.log([1e-10] if mode=='diffusion' else [1e-10,1e-10]),np.log([1e-4] if mode=='diffusion' else [1e-4,1e-2])),max_nfev=60)
        p=model(fit.x); fine=model(fit.x,80,30)
        for regime,mask in [('train',(tt>0)&(tt<=600)),('holdout',(tt>600)&(tt<=1700)),('boundary_fault',(tt>1700))]:
            scores.append(dict(model=mode,regime=regime,alpha_m2_s=np.exp(fit.x[0]),exchange_s_inv=0 if len(fit.x)==1 else np.exp(fit.x[1]),temperature_rmse_C=rmse(p[mask,1:-1],obs[mask,1:-1]),refinement_rmse_C=rmse(p[mask,1:-1],fine[mask,1:-1]),optimizer_success=fit.success))
        for k,time in enumerate(tt):
            for j,z in enumerate(Z):preds.append(dict(model=mode,time_min=time,elevation_mm=z,predicted_C=p[k,j],observed_C=obs[k,j]))
    pd.DataFrame(scores).to_csv(out/'thermal_scores.csv',index=False);pd.DataFrame(preds).to_csv(out/'thermal_predictions.csv',index=False)
    # Cross-experiment heave-only baseline, equal 10-minute sampling, no target fitting.
    hs=[];hp=[]
    for a,b,cap in [(1,2,880),(2,1,880),(3,4,1700),(4,3,1700)]:
        tgrid=np.arange(10,cap+1,10.); h1=interp(raw[a][1][0],raw[a][1][1],tgrid);h2=interp(raw[b][1][0],raw[b][1][1],tgrid)
        fn=lambda x,t:x[0]*(1-np.exp(-t/x[1])); fit=least_squares(lambda x:fn(x,tgrid)-h1,[2,200],bounds=([0,1],[20,5000]));p=fn(fit.x,tgrid)
        hs.append(dict(train_test=a,heldout_test=b,horizon_min=cap,asymptote_mm=fit.x[0],timescale_min=fit.x[1],train_rmse_mm=rmse(fn(fit.x,tgrid),h1),heldout_rmse_mm=rmse(p,h2)))
        for time,o,pp in zip(tgrid,h2,p):hp.append(dict(train_test=a,heldout_test=b,time_min=time,observed_mm=o,predicted_mm=pp))
    pd.DataFrame(hs).to_csv(out/'heave_transfer_scores.csv',index=False);pd.DataFrame(hp).to_csv(out/'heave_transfer_predictions.csv',index=False)
    # Uptake files already normalized to equivalent mm (paper Fig. 13b,17b). Compare no intercept across experiments.
    uptake=[]; us=[]
    for i in (2,4):
        a=d[f'Test{i}_Water uptake during freezing.csv'].dropna(axis=1,how='all');h=raw[i][1];x=a.iloc[:,0].values;y=a.iloc[:,1].values
        hv=interp(h[0],h[1],x); # use local +/- 10 min median to limit displacement noise; no extrapolation except known zero origin
        hv=np.array([0 if q==0 else np.median(h.loc[abs(h[0]-q)<=10,1]) if (abs(h[0]-q)<=10).any() else np.nan for q in x]);
        for time,u,v in zip(x,y,hv):uptake.append(dict(test=i,time_min=time,uptake_mm=u,heave_mm=v))
    u=pd.DataFrame(uptake);u.to_csv(out/'uptake_pairs.csv',index=False)
    for a,b in [(2,4),(4,2)]:
        x=u[u.test==a].dropna();y=u[u.test==b].dropna();coef=float(x.uptake_mm@x.heave_mm/(x.uptake_mm@x.uptake_mm));us.append(dict(train_test=a,heldout_test=b,coefficient=coef,train_rmse_mm=rmse(coef*x.uptake_mm,x.heave_mm),heldout_rmse_mm=rmse(coef*y.uptake_mm,y.heave_mm),unit_slope_rmse_mm=rmse(y.uptake_mm,y.heave_mm)))
    pd.DataFrame(us).to_csv(out/'uptake_transfer_scores.csv',index=False)
    summary=dict(version='0.9.3.1',csv_files=len(files),rows=sum(len(a) for a in d.values()),published_md5_verified=len(FILES),calibration_values=sum(r['values'] for r in calibration),calibration_max_abs_error_pct=max(r['max_abs_error_pct'] for r in calibration),thermal_models=2,water_response_folds=12,heave_transfer_folds=4,uptake_transfer_folds=2,scope='observational reduced-order benchmark; not saturated THM or SP calibration')
    (out/'summary_v0931.json').write_text(json.dumps(summary,indent=2));print(summary)
    return summary

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',required=True);p.add_argument('--out',required=True);a=p.parse_args();run(a.source,a.out)
