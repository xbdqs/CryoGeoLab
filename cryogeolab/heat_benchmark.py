"""Analytical verification and held-out-year interior-temperature reconstruction."""
from pathlib import Path
import argparse, hashlib, json, zipfile
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import erf
from .heat1d import HeatColumn,PhaseLaw
from .thermal import RHO_W,L_F
from . import __version__
def analytical():
    rows=[]; profiles=[]; C=2e6; k=2.; alpha=k/C
    for n in (20,40,80):
        m=HeatColumn(1,n,k,PhaseLaw(C)); end=86400.; times=np.linspace(0,end,n*2+1); initial=np.sin(np.pi*m.z); y,d=m.integrate(initial,times,np.zeros(len(times)),np.zeros(len(times))); exact=initial*np.exp(-alpha*np.pi**2*end)
        rows.append(dict(case='linear_sine',cells=n,dt_s=times[1],rmse_C=np.sqrt(np.mean((y[-1]-exact)**2)),front_m=np.nan,exact_front_m=np.nan,**d))
        for x,v,e in zip(m.z,y[-1],exact): profiles.append(('linear_sine',n,x,v,e))
    latent=RHO_W*L_F*.1; warm=5.; end=172800.; ste=C*warm/latent; lam=brentq(lambda l:np.sqrt(np.pi)*l*np.exp(l*l)*erf(l)-ste,1e-9,3); s=2*lam*np.sqrt(alpha*end)
    for n in (40,80,160):
        m=HeatColumn(2,n,k,PhaseLaw(C,latent,0.,.02)); times=np.linspace(0,end,n*4+1); y,d=m.integrate(np.zeros(n),times,np.full(len(times),warm),None); t=y[-1]; frac=m.law.fraction(t); front=float(np.interp(.5,frac[::-1],m.z[::-1])); exact=np.maximum(0,warm*(1-erf(m.z/(2*np.sqrt(alpha*end)))/erf(lam)))
        rows.append(dict(case='stefan_melting',cells=n,dt_s=times[1],rmse_C=np.sqrt(np.mean((t-exact)**2)),front_m=front,exact_front_m=s,**d))
        for x,v,e in zip(m.z,t,exact): profiles.append(('stefan_melting',n,x,v,e))
    return pd.DataFrame(rows),pd.DataFrame(profiles,columns=['case','cells','depth_m','temperature_C','exact_C'])
def select_cases(path,limit):
    """Alphabetical site order; first eligible triplet and two complete years, no selection by test error."""
    with zipfile.ZipFile(path) as z:
        count=0
        for name in sorted(z.namelist()):
            if not name.endswith('.csv'): continue
            with z.open(name) as f: a=pd.read_csv(f,comment='#',low_memory=False)
            time=pd.to_datetime(a.pop('timestamp'),errors='coerce',utc=True).dt.tz_localize(None).dt.normalize(); a.index=time; a=a.loc[~a.index.isna()]; cols={}
            for c in a:
                try: dep=float(c)
                except ValueError: continue
                if 0<=dep<=4: cols[dep]=c
            depths=sorted(cols); triples=[(l,m,r) for i,l in enumerate(depths) for j,m in enumerate(depths[i+1:],i+1) for r in depths[j+1:] if l<=1 and .4<=r-l<=3 and .2<=(m-l)/(r-l)<=.8]
            if not triples or a.empty: continue
            a=a.apply(pd.to_numeric,errors='coerce').groupby(level=0).mean(); a=a.where((a>=-100)&(a<=70)); found=False
            for l,m,r in triples:
                for year in range(a.index.year.min(),a.index.year.max()):
                    idx=pd.date_range(f'{year}-01-01',f'{year+1}-12-31'); b=a[[cols[l],cols[m],cols[r]]].reindex(idx)
                    if b.notna().all().all():
                        yield Path(name).stem,(l,m,r),b; count+=1; found=True;break
                if found: break
            if count>=limit: return
def simulate(b,depths,alpha,latent,n=20,substeps=1):
    l,m,r=depths; length=r-l; col=HeatColumn(length,n,alpha*2e6,PhaseLaw(2e6,latent,-1.,0.)); a=b.to_numpy(float); times=np.arange(len(a))*86400.; initial=a[0,0]+(a[0,2]-a[0,0])*col.z/length
    y,d=col.integrate(initial,times,a[:,0],a[:,2],substeps=substeps); pred=np.array([np.interp(m-l,np.r_[0,col.z,length],np.r_[a[i,0],t,a[i,2]]) for i,t in enumerate(y)]);return pred,d
def field(path,limit):
    candidates=[]; predictions=[]; scores=[]
    for site,depths,b in select_cases(path,limit):
        a=b.to_numpy(float); year=b.index[0].year; test=b.index.year==year+1; l,m,r=depths
        linear=a[:,0]+(a[:,2]-a[:,0])*(m-l)/(r-l); preds={'linear_depth':(linear,{})}
        for kind,latent in [('heat_constant',0.),('heat_phase',RHO_W*L_F*.08)]:
            options=[]; cal=b[b.index.year==year]
            for alpha in (2e-7,5e-7,1e-6,2e-6):
                try:
                    y,d=simulate(cal,depths,alpha,latent); rmse=float(np.sqrt(np.mean((y[90:]-cal.iloc[90:,1])**2))); options.append((rmse,alpha)); candidates.append((site,kind,alpha,latent,rmse,'ok'))
                except RuntimeError: candidates.append((site,kind,alpha,latent,np.nan,'nonconverged'))
            if not options: raise RuntimeError(f'no converged calibration: {site}/{kind}')
            _,alpha=min(options); y,d=simulate(b,depths,alpha,latent); preds[kind]=(y,dict(alpha_m2_s=alpha,latent_J_m3=latent,**d))
        for model,(y,d) in preds.items():
            error=y[test]-a[test,1]; scores.append(dict(site=site,model=model,shallow_m=l,target_m=m,deep_m=r,calibration_year=year,test_year=year+1,n_test=int(test.sum()),rmse_C=np.sqrt(np.mean(error**2)),mae_C=np.mean(np.abs(error)),bias_C=np.mean(error),**d))
            for date,truth,p,lo,hi in zip(b.index[test],a[test,1],y[test],a[test,0],a[test,2]): predictions.append((site,model,date.date().isoformat(),truth,p,lo,hi))
        print('field case',site,year,depths,flush=True)
    return pd.DataFrame(candidates,columns=['site','model','alpha_m2_s','latent_J_m3','calibration_rmse_C','status']),pd.DataFrame(scores),pd.DataFrame(predictions,columns=['site','model','date','observed_C','predicted_C','shallow_C','deep_C'])
def main(raw,out,limit):
    out=Path(out);out.mkdir(parents=True,exist_ok=True); path=Path(raw)/'D010_CanadaGroundTemperature/individual_csv.zip'
    a,p=analytical(); a.to_csv(out/'analytical_scores.csv',index=False);p.to_csv(out/'analytical_profiles.csv',index=False); print(a.to_string(index=False),flush=True)
    c,s,y=field(path,limit); c.to_csv(out/'field_calibration.csv',index=False);s.to_csv(out/'field_scores.csv',index=False);y.to_csv(out/'field_predictions.csv',index=False)
    summary={'version':__version__,'field_sites':int(s.site.nunique()) if len(s) else 0,'field_models':s.groupby('model').rmse_C.mean().to_dict() if len(s) else {},'max_analytic_relative_energy_residual':float(a.relative_energy_residual.max()),'raw_sha256':hashlib.file_digest(path.open('rb'),'sha256').hexdigest()}
    (out/'summary_v070.json').write_text(json.dumps(summary,indent=2)); print(summary,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--raw',required=True);p.add_argument('--out',required=True);p.add_argument('--sites',type=int,default=6);a=p.parse_args();main(a.raw,a.out,a.sites)
