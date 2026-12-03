"""Monthly temperature harmonics and forward-year depth transfer."""
from pathlib import Path
import argparse, calendar, hashlib, io, json, re, shutil, tempfile, zipfile
import numpy as np
import pandas as pd
from . import __version__
OMEGA=2*np.pi/(365.2425*86400)
MONTHS=np.arange(1,13)
ANGLE=2*np.pi*(MONTHS-.5)/12
X=np.column_stack([np.ones(12),np.cos(ANGLE),np.sin(ANGLE)])
PINV=np.linalg.pinv(X)

def harmonic(y):
    y=np.asarray(y,float)
    if y.shape!=(12,) or not np.isfinite(y).all(): raise ValueError('12 finite monthly means required')
    if np.ptp(y)<1e-10: return float(y.mean()),0j,np.nan
    m,a,b=PINV@y; z=complex(a,b)
    sst=np.sum((y-y.mean())**2); r2=1-np.sum((y-X@np.array([m,a,b]))**2)/sst if sst>0 else np.nan
    return m,z,r2

def wave_metrics(z1,z2,dz):
    if dz<=0 or abs(z1)<1e-10 or abs(z2)<1e-10: return (np.nan,)*4
    r=z2/z1; atten=-np.log(abs(r)); lag=np.angle(r)
    aa=OMEGA*dz**2/(2*atten**2) if atten>.05 else np.nan
    ap=OMEGA*dz**2/(2*lag**2) if .05<lag<np.pi else np.nan
    return atten,lag*365.2425/(2*np.pi),aa,ap

def daily_month(frame,dataset,site,depth,variable='temperature'):
    v=pd.to_numeric(frame,errors='coerce'); v.index=pd.to_datetime(v.index,errors='coerce',utc=True).normalize().tz_localize(None)
    v=v[~v.index.isna()]; v=v.where(v.between(-100,70) if variable=='temperature' else v.between(0,1))
    v=v.groupby(level=0).mean().sort_index(); g=v.resample('MS').agg(['mean','count']); g=g[g['count']>0].copy()
    g['days_expected']=g.index.days_in_month; g['coverage']=g['count']/g.days_expected; g['accepted']=g.coverage>=.8
    g['dataset']=dataset; g['site']=site; g['depth_m']=depth; g['variable']=variable; g['year']=g.index.year; g['month']=g.index.month
    return g.reset_index(drop=True).rename(columns={'mean':'value','count':'valid_days'})

def parse_tibet_daily(book,site):
    a=pd.read_excel(book,sheet_name='daily',header=None); dates=pd.to_datetime(a.iloc[2:,0],errors='coerce'); out=[]; depth=None
    for j in range(1,a.shape[1]):
        if pd.notna(a.iloc[0,j]):
            m=re.search(r'(\d+(?:\.\d+)?)\s*cm',str(a.iloc[0,j])); depth=float(m.group(1))/100 if m else None
        var={'ST':'temperature','SM':'moisture'}.get(str(a.iloc[1,j]).strip())
        if depth is None or var is None: raise ValueError(f'Unknown Tibet header {site} {j}')
        out.append(daily_month(pd.Series(a.iloc[2:,j].to_numpy(),index=dates),'D008',site,depth,var))
    return out

def read_tibet(path):
    out=[]; inv=[]
    with tempfile.TemporaryDirectory() as temp, zipfile.ZipFile(path) as outer:
        inner=Path(temp)/'inner.zip'
        with outer.open('upload data.zip') as src,inner.open('wb') as dst: shutil.copyfileobj(src,dst)
        with zipfile.ZipFile(inner) as z:
            for n in z.namelist():
                if n.endswith('/'): continue
                inv.append({'member':n,'role':'regional_upscaled_daily' if n.startswith('Long-term upscaled data/') and n.endswith('.xlsx') else 'inventory_only'})
                if inv[-1]['role']=='regional_upscaled_daily': out.extend(parse_tibet_daily(io.BytesIO(z.read(n)),Path(n).stem))
    return out,inv

def read_alaska(path):
    with zipfile.ZipFile(path) as z: a=pd.read_csv(z.open('data/PF_AK_v0.1.csv'),na_values=[-999.99])
    a['month']=a.Month.map({calendar.month_abbr[i]:i for i in MONTHS}); a['year']=a.Year; a['site']=a.Code.astype(str)
    if a.duplicated(['site','year','month']).any() or a.month.isna().any(): raise ValueError('Invalid Alaska month keys')
    out=[]; lookup={'Tsur':0.,'Ts25cm':.25,'Ts50cm':.5,'Ts75cm':.75,'Ts100cm':1.}
    for col,dep in lookup.items():
        b=a[['site','year','month',col]].rename(columns={col:'value'}).copy(); b['dataset']='D009'; b['depth_m']=dep; b['variable']='temperature'; b['accepted']=b.value.between(-100,70); b['valid_days']=np.nan; b['days_expected']=np.nan; b['coverage']=np.nan; out.append(b)
    snow=a.loc[a.Snod.ge(0)&a.Tair.notna()&a.Tsur.notna(),['site','year','month','Snod','Tair','Tsur']].copy(); snow['surface_air_difference_C']=snow.Tsur-snow.Tair; snow['cold_air']=snow.Tair<0
    return out,snow,a

def read_canada(path):
    out=[]; audit=[]
    with zipfile.ZipFile(path) as z:
        for n in sorted(z.namelist()):
            if not n.endswith('.csv'): continue
            with z.open(n) as f: a=pd.read_csv(f,comment='#',low_memory=False)
            site=Path(n).stem; ts=pd.to_datetime(a.pop('timestamp'),errors='coerce',utc=True); dates=ts.dt.normalize(); duplicates=int(dates.duplicated().sum()); valid_depths=0; skipped=[]; nonnull=0
            for c in a:
                try: dep=float(c)
                except ValueError: skipped.append(c); continue
                if not np.isfinite(dep) or dep<0: skipped.append(c); continue
                v=pd.to_numeric(a[c],errors='coerce'); nonnull+=int(v.notna().sum()); valid_depths+=1
                out.append(daily_month(pd.Series(v.to_numpy(),index=ts),'D010',site,dep))
            audit.append({'site':site,'rows':len(a),'valid_depth_columns':valid_depths,'nonnull_temperature_values':nonnull,'invalid_timestamps':int(ts.isna().sum()),'duplicate_daily_timestamps':duplicates,'skipped_columns':';'.join(skipped)})
    return out,audit

def analyze_pairs(monthly):
    temps=monthly[(monthly.variable=='temperature')&monthly.accepted].copy()
    if temps.duplicated(['dataset','site','depth_m','year','month']).any(): raise ValueError('Duplicate monthly keys')
    yearly=[]; pairs=[]; pred=[]
    for (ds,site), g in temps.groupby(['dataset','site'],sort=True):
        p=g.pivot(index=['year','month'],columns='depth_m',values='value').sort_index(); depths=sorted(p.columns); histories={}
        for year,h in p.groupby(level=0):
            h=h.droplevel(0).reindex(MONTHS); fitted={}
            for d in depths:
                y=h[d].to_numpy()
                if np.isfinite(y).all():
                    m,z,r2=harmonic(y); fitted[d]=(m,z,r2,y); yearly.append((ds,site,d,year,m,abs(z),(np.angle(z)*365.2425/(2*np.pi)%365.2425 if abs(z)>=1e-10 else np.nan),r2))
            for d1,d2 in zip(depths,depths[1:]):
                if d1 not in fitted or d2 not in fitted or d2-d1<.099999: continue
                m1,z1,r1,y1=fitted[d1]; m2,z2,r2,y2=fitted[d2]
                at,lag,aa,ap=wave_metrics(z1,z2,d2-d1)
                quality=bool(r1>=.8 and r2>=.8 and abs(z1)>=1 and abs(z2)>=.5)
                physical=bool(quality and np.isfinite(aa) and np.isfinite(ap))
                pairs.append((ds,site,d1,d2,year,abs(z1),abs(z2),r1,r2,at,lag,aa,ap,quality,physical))
                key=(d1,d2); hist=histories.setdefault(key,[])
                # Forward prediction: previous paired full years only. Current shallow observations are available, not current deep values.
                if len(hist)>=2 and abs(z1)>=1:
                    mean_offset=np.mean([i[0] for i in hist]); transfer=np.mean([i[1] for i in hist]); clim=np.mean([i[2] for i in hist],axis=0); zp=z1*transfer
                    models={'deep_climatology':clim,'shallow_offset':y1+mean_offset,'harmonic_transfer':m1+mean_offset+zp.real*np.cos(ANGLE)+zp.imag*np.sin(ANGLE)}
                    for model, yp in models.items():
                        pred.append((ds,site,d1,d2,year,len(hist),model,float(np.sqrt(np.mean((yp-y2)**2))),float(np.mean(np.abs(yp-y2)))))
                if abs(z1)>=1: hist.append((m2-m1,z2/z1,y2))
    return (pd.DataFrame(yearly,columns='dataset site depth_m year mean_C amplitude_C peak_phase_day r2'.split()),pd.DataFrame(pairs,columns='dataset site shallow_m deep_m year shallow_amp_C deep_amp_C shallow_r2 deep_r2 log_attenuation lag_days alpha_amplitude_m2_s alpha_phase_m2_s harmonic_quality physical_candidate'.split()),pd.DataFrame(pred,columns='dataset site shallow_m deep_m year n_prior_years model rmse_C mae_C'.split()))

def main(raw,out):
    raw=Path(raw); out=Path(out); out.mkdir(parents=True,exist_ok=True)
    files=[next((raw/'D008_TibetObs').glob('*.zip')),next((raw/'D009_AlaskaPermafrost').glob('*.zip')),raw/'D010_CanadaGroundTemperature/individual_csv.zip']
    hashes=[]
    for f in files:
        h=hashlib.sha256()
        with f.open('rb') as stream:
            for chunk in iter(lambda:stream.read(8*1024*1024),b''): h.update(chunk)
        hashes.append({'path':str(f.relative_to(raw)),'sha256':h.hexdigest(),'bytes':f.stat().st_size})
    print('D008: regional daily data',flush=True); t,inv=read_tibet(files[0]); print('D009: monthly data',flush=True); a,snow,ak=read_alaska(files[1]); print('D010: all station CSV files',flush=True); c,audit=read_canada(files[2]); print('Harmonic and forward-year analysis',flush=True)
    monthly=pd.concat(t+a+c,ignore_index=True); monthly=monthly[['dataset','site','depth_m','variable','year','month','value','valid_days','days_expected','coverage','accepted']].sort_values(['dataset','site','depth_m','variable','year','month']).reset_index(drop=True)
    annual,pairs,pred=analyze_pairs(monthly)
    ps=pairs[pairs.physical_candidate].copy(); ps['log10_alpha_ratio']=np.log10(ps.alpha_amplitude_m2_s/ps.alpha_phase_m2_s)
    bysite=pred.groupby(['dataset','site','model'],as_index=False)[['rmse_C','mae_C']].mean(); scores=bysite.groupby(['dataset','model'],as_index=False).agg(sites=('site','nunique'),site_equal_rmse_C=('rmse_C','mean'),site_equal_mae_C=('mae_C','mean'))
    tables={'input_hashes':pd.DataFrame(hashes),'tibet_archive_inventory':pd.DataFrame(inv),'canada_station_audit':pd.DataFrame(audit),'monthly_observations':monthly,'annual_harmonics':annual,'depth_pair_harmonics':pairs,'physical_pair_candidates':ps,'forward_year_scores':pred,'forward_site_scores':bysite,'forward_summary':scores,'alaska_snow_air_surface':snow}
    for name,table in tables.items(): table.to_csv(out/(name+'.csv'),index=False)
    summary={'version':__version__,'alaska_rows':len(ak),'canada_station_files':len(audit),'canada_nonnull_temperatures':int(pd.DataFrame(audit).nonnull_temperature_values.sum()),'tibet_inventory_files':len(inv),'datasets':{}}
    for ds,g in monthly.groupby('dataset'):
        p=pairs[pairs.dataset==ds]; q=ps[ps.dataset==ds]; r=pred[pred.dataset==ds]; h=annual[annual.dataset==ds]
        summary['datasets'][ds]={'sites_or_regions':g.site.nunique(),'monthly_rows':len(g),'accepted_temperature_months':int(((g.variable=='temperature')&g.accepted).sum()),'accepted_moisture_months':int(((g.variable=='moisture')&g.accepted).sum()),'full_depth_years':len(h),'adjacent_pair_years':len(p),'physical_candidates':len(q),'physical_candidate_sites':q.site.nunique(),'median_alpha_amplitude':float(q.alpha_amplitude_m2_s.median()) if len(q) else None,'median_alpha_phase':float(q.alpha_phase_m2_s.median()) if len(q) else None,'forward_pair_years':len(r)//3,'forward_sites':r.site.nunique()}
    (out/'summary_v060.json').write_text(json.dumps(summary,indent=2),encoding='utf8'); print(json.dumps(summary,indent=2),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--raw',required=True); p.add_argument('--out',required=True); a=p.parse_args(); main(a.raw,a.out)
