"""Held-out diagnostics on archived, standardized observations; no raw data redistributed.
Reduced models, not validation of the coupled THMD solver. See docs/RC3_VALIDATION.md.
"""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import least_squares


def rmse(a,b):
    return float(np.sqrt(np.mean((np.asarray(a)-np.asarray(b))**2)))


def lag_curve(x,initial,tau,offset):
    a=np.exp(-1/tau); y=np.empty(len(x)); last=initial
    for i,v in enumerate(x):
        last=a*last+(1-a)*(v+offset);y[i]=last
    return y


def fit_lag(x,y):
    """Use only training observations. Grid search tau; analytical offset for each tau."""
    best=None
    for tau in np.geomspace(.25,24,64):
        p=lag_curve(x[1:],y[0],tau,0); b=lag_curve(np.zeros(len(x)-1),0,tau,1)
        offset=float(np.dot(b,y[1:]-p)/np.dot(b,b)); err=rmse(p+b*offset,y[1:])
        if best is None or err<best[0]:best=(err,float(tau),offset)
    return best


def harmonic_predict(x,y):
    """Two training annual harmonics; ridge stabilizes weak shallow signals (1 C^2)."""
    ang=2*np.pi*np.arange(12)/12;w=np.exp(1j*ang)
    xx=x[:24].reshape(2,12);yy=y[:24].reshape(2,12)
    X=2/12*(xx@w);Y=2/12*(yy@w)
    gain=np.vdot(X,Y)/(np.vdot(X,X).real+1.)
    target=x[24:];amp=2/12*np.dot(target,w)
    return target.mean()+np.mean(yy-xx)+np.real(amp*gain*np.conjugate(w))


def field_validation(f):
    f=f[(f.variable=='temperature') & f.accepted & f.value.notna()].copy()
    f['m']=12*f.year+f.month-1
    rows=[];pred=[]
    for (dataset,site),g in f.groupby(['dataset','site'],sort=True):
        p=g.pivot(index='m',columns='depth_m',values='value').sort_index(); depths=list(p.columns)
        for a,b in zip(depths,depths[1:]):
            q=p[[a,b]].dropna(); months=set(q.index)
            # Last three complete consecutive calendar years, selected on availability only.
            starts=[int(m) for m in q.index if m%12==0 and all(m+j in months for j in range(36))]
            if not starts:continue
            start=max(starts);q=q.loc[start:start+35];x,y=q[a].to_numpy(),q[b].to_numpy()
            err,tau,offset=fit_lag(x[:24],y[:24]); clim=y[:24].reshape(2,12).mean(axis=0); off=float(np.mean(y[:24]-x[:24]))
            models={'climatology':clim,'shallow_offset':x[24:]+off,'lag_transfer':lag_curve(x[24:],y[23],tau,offset),'harmonic_transfer':harmonic_predict(x,y)}
            for model,v in models.items():
                rows.append(dict(dataset=dataset,site=site,shallow_m=a,deep_m=b,train_start_year=start//12,test_year=start//12+2,model=model,tau_months=tau if model=='lag_transfer' else np.nan,offset_C=offset if model=='lag_transfer' else off if model=='shallow_offset' else np.nan,train_rmse_C=err if model=='lag_transfer' else np.nan,rmse_C=rmse(v,y[24:]),mae_C=float(np.mean(abs(v-y[24:])))))
                for i,(obs,pr) in enumerate(zip(y[24:],v),1):pred.append(dict(dataset=dataset,site=site,shallow_m=a,deep_m=b,year=start//12+2,month=i,model=model,observed_C=obs,predicted_C=pr))
    return pd.DataFrame(rows),pd.DataFrame(pred)


def mri_validation(f):
    T=f.pivot(index='time_min',columns='elevation_mm',values='temperature_C');W=f.pivot(index='time_min',columns='elevation_mm',values='theta_pct').reindex_like(T)
    t=T.index.to_numpy();z=T.columns.to_numpy();T=T.to_numpy();W=W.to_numpy();base=np.nanmedian(W[(t>=5)&(t<=30)],axis=0)
    train=(t>30)&(t<=600);test=(t>600)&(t<=1700);rows=[];pred=[]
    for j,depth in enumerate(z):
        cols=np.arange(len(z))!=j;mask=train[:,None]&cols[None,:]&np.isfinite(T)&np.isfinite(W)&np.isfinite(base)[None,:]
        target=test&np.isfinite(T[:,j])&np.isfinite(W[:,j]);
        if not target.any():continue
        for name in ('temperature_only','temperature_time'):
            def model(p):
                e=np.exp(-np.maximum(-T,0)/p[1]);
                if len(p)==3:e*=np.exp(-np.maximum(t[:,None]-30,0)/p[2])
                return base[None,:]*(p[0]+(1-p[0])*e)
            init=[.1,.5] if name=='temperature_only' else [.1,.5,800.]
            lo=[0,.01] if len(init)==2 else [0,.01,10];hi=[.8,20] if len(init)==2 else [.8,20,50000]
            fit=least_squares(lambda p:(model(p)-W)[mask],init,bounds=(lo,hi));v=model(fit.x)
            rows.append(dict(heldout_elevation_mm=depth,model=name,train_points=int(mask.sum()),test_points=int(target.sum()),residual_fraction=fit.x[0],scale_C=fit.x[1],scale_min=fit.x[2] if len(init)==3 else np.nan,train_rmse_pp=rmse(v[mask],W[mask]),test_rmse_pp=rmse(v[target,j],W[target,j]),optimizer_success=bool(fit.success)))
            for ti,o,pr in zip(t[target],W[target,j],v[target,j]):pred.append(dict(elevation_mm=depth,time_min=ti,model=name,observed_pct=o,predicted_pct=pr))
    return pd.DataFrame(rows),pd.DataFrame(pred)


def run(root,out):
    root=Path(root);out=Path(out);out.mkdir(parents=True,exist_ok=True)
    inputs={'field':root/'v060/monthly_observations.csv','mri':root/'v0931/test4_paired.csv'}
    hashes={k:hashlib.sha256(v.read_bytes()).hexdigest() for k,v in inputs.items()}
    fs,fp=field_validation(pd.read_csv(inputs['field']));ms,mp=mri_validation(pd.read_csv(inputs['mri']))
    sites=fs.groupby(['dataset','site','model'],as_index=False).rmse_C.mean();summary=sites.groupby(['dataset','model'],as_index=False).agg(sites=('site','size'),mean_site_rmse_C=('rmse_C','mean'),median_site_rmse_C=('rmse_C','median'))
    paired=sites.pivot(index=['dataset','site'],columns='model',values='rmse_C').reset_index();boot=[];rng=np.random.default_rng(20261126)
    for ds,g in paired.groupby('dataset'):
        for baseline in ('climatology','shallow_offset','harmonic_transfer'):
            d=(g.lag_transfer-g[baseline]).to_numpy();ci=np.quantile(rng.choice(d,(2000,len(d)),replace=True).mean(axis=1),[.025,.975]) if len(d)>=10 else [np.nan,np.nan]
            boot.append(dict(dataset=ds,baseline=baseline,sites=len(d),lag_better=int((d<0).sum()),mean_delta_C=d.mean(),site_bootstrap_low_C=ci[0],site_bootstrap_high_C=ci[1]))
    for name,f in [('field_scores',fs),('field_predictions',fp),('field_site_scores',sites),('field_summary',summary),('field_paired',pd.DataFrame(boot)),('mri_scores',ms),('mri_predictions',mp)]:f.to_csv(out/(name+'.csv'),index=False)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    figdir=out/'figures';figdir.mkdir(exist_ok=True)
    def save(fig,name):
        for ext in ('png','svg'):fig.savefig(figdir/(name+'.'+ext),dpi=180,bbox_inches='tight')
        plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,4));summary.pivot(index='dataset',columns='model',values='mean_site_rmse_C').plot.bar(ax=ax,rot=0);ax.set(ylabel='Mean site RMSE (°C)',xlabel='Dataset');save(fig,'field_validation')
    fig,ax=plt.subplots(figsize=(7,4));ms.pivot(index='heldout_elevation_mm',columns='model',values='test_rmse_pp').plot.bar(ax=ax,rot=0);ax.set(xlabel='Held-out elevation (mm)',ylabel='RMSE (percentage points)');save(fig,'mri_holdout')
    fig,ax=plt.subplots(figsize=(7,4));s=mp[mp.elevation_mm==20];one=s[s.model=='temperature_only'];ax.plot(one.time_min,one.observed_pct,label='Observed',color='black');
    for model,g in s.groupby('model'):ax.plot(g.time_min,g.predicted_pct,label=model)
    ax.set(xlabel='Time (min)',ylabel='Liquid water (%)');ax.legend();save(fig,'mri_20mm')
    result=dict(input_sha256=hashes,field_pairs=len(fs)//4,field_sites=int(sites[['dataset','site']].drop_duplicates().shape[0]),field_prediction_rows=len(fp),mri_folds=len(ms),mri_prediction_rows=len(mp),scope='reduced observation-driven diagnostics, not validation of full THMD solver')
    (out/'summary.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result,indent=2));print(summary.to_string(index=False));print(ms.to_string(index=False));return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',default=str(Path(__file__).resolve().parent.parent/'results'));p.add_argument('--out',required=True);a=p.parse_args();run(a.root,a.out)
