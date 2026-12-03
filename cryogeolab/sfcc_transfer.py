"""Source-held-out SFCC prediction and bounded monotone curve prototypes.
No held-out response is used for prediction; held-out x values are query coordinates.
"""
import argparse, json, platform, sys
from pathlib import Path
import numpy as np
import pandas as pd
import scipy
from scipy.optimize import least_squares
from .run import get_dir, sfcc, sha256
from .sfcc_benchmark import benchmark, split_mask

FEATURES=['porosity','sat','sand','silt','clay']
GRID=np.geomspace(.05,20,241)
METHODS=['raw_count_weighted','curve_equal','source_equal','metadata_source_equal']

def group_sources(meta):
    """Union author-year groups sharing a DOI, conservatively preserving author-year clusters."""
    labels=meta.source_author_year.astype(str).tolist(); parent={v:v for v in labels}
    def find(x):
        while parent[x]!=x:
            parent[x]=parent[parent[x]]; x=parent[x]
        return x
    for _,g in meta.assign(doi=meta.DOI.fillna('').str.strip().str.lower().str.replace(r'^https?://(dx\.)?doi\.org/','',regex=True)).groupby('doi'):
        if not g.doi.iloc[0]: continue
        a=find(g.source_author_year.iloc[0])
        for s in g.source_author_year:
            b=find(s); parent[b]=a
    return [find(v) for v in labels]

def features(meta):
    a=meta[FEATURES].apply(pd.to_numeric,errors='coerce')
    a[['porosity','sat']]=a[['porosity','sat']].where(a[['porosity','sat']].ge(0)&a[['porosity','sat']].le(1))
    tex=a[['sand','silt','clay']].copy(); sums=tex.sum(axis=1,min_count=3)
    frac=tex.ge(0).all(axis=1)&tex.le(1).all(axis=1)&sums.between(.95,1.05)
    pct=tex.ge(0).all(axis=1)&tex.le(100).all(axis=1)&sums.between(95,105)
    tex.loc[pct]=tex.loc[pct]/100; tex.loc[~(frac|pct)]=np.nan
    a[['sand','silt','clay']]=tex
    return a

def hill(x,p):
    a,b,scale,shape=p
    return a+(1-a)*b/(1+(np.asarray(x)/scale)**shape)

def prototype(x,y):
    """Six fixed starts, bounds on residual and total within screened [0,1] domain."""
    starts=[[.02,min(.98,max(.02,float(max(y)))),s,h] for s in (.1,1,5) for h in (.6,2)]
    sols=[least_squares(lambda p:hill(x,p)-y,p,bounds=([0,0,.001,.05],[1,1,100,10]),max_nfev=500) for p in starts]
    ok=[s for s in sols if s.success and np.isfinite(s.cost)]
    if not ok:raise RuntimeError('No converged start')
    best=min(ok,key=lambda s:s.cost); rmse=lambda s:np.sqrt(2*s.cost/len(x))
    near=[s for s in ok if rmse(s)<=rmse(best)+max(1e-5,.01*rmse(best))]
    curves=np.array([hill(GRID,s.x) for s in near]); params=np.array([s.x for s in near]); spread=np.ptp(curves,axis=0)
    return best.x,dict(n_starts=len(sols),n_converged=len(ok),n_near=len(near),fit_rmse=float(rmse(best)),near_max_prediction_spread=float(spread.max()),near_scale_spread=float(np.ptp(params[:,2])),near_shape_spread=float(np.ptp(params[:,3])),jacobian_condition=float(np.linalg.cond(best.jac)))

def weights(train,target,method):
    if method=='raw_count_weighted': w=train.n_raw.to_numpy(float)
    elif method=='curve_equal': w=np.ones(len(train))
    else:
        w=1/train.groupby('group').group.transform('size').to_numpy(float)
        if method=='metadata_source_equal':
            # Fixed bandwidth, no target-based tuning or imputation. Equal feature blocks.
            a=train[FEATURES].to_numpy(float); b=target[FEATURES].to_numpy(float)
            shared=np.isfinite(a)&np.isfinite(b); block=np.array([1.,1.,1/3,1/3,1/3]); den=(shared*block).sum(axis=1)
            delta=np.where(shared,a-b,0); dist=np.divide((delta**2*block).sum(axis=1),den,out=np.zeros(len(a)),where=den>0)
            # Missing pairs fall back to the source prior; missingness does not imply similarity.
            similarity=np.where(den>0,np.exp(-dist/(2*.25**2)),.5)
            w=w*similarity if np.isfinite(b).any() else w
        elif method!='source_equal': raise ValueError(method)
    return w/w.sum()

def paired_bootstrap(scores,baseline='source_equal',seed=20261125,n=5000):
    p=scores.pivot(index='group',columns='method',values='source_median_rmse').dropna(); rng=np.random.default_rng(seed); i=rng.integers(0,len(p),(n,len(p))); rows=[]
    for m in p.columns:
        if m==baseline: continue
        d=(p[m]-p[baseline]).to_numpy(); boot=d[i].mean(axis=1)
        rows.append(dict(method=m,baseline=baseline,n_groups=len(d),mean_paired_delta=float(d.mean()),ci_low=float(np.quantile(boot,.025)),ci_high=float(np.quantile(boot,.975)),n_groups_improved=int((d<0).sum())))
    return pd.DataFrame(rows)

def transfer(bins,meta,audit,out):
    meta=meta.drop(columns=['phase']).rename(columns={'Unnamed: 0':'curve_id'}).merge(audit[['curve_id','source_author_year','phase','n_raw']],on='curve_id',validate='one_to_one'); meta['group']=group_sources(meta); meta=meta[meta.curve_id.isin(bins.curve_id)].copy(); meta[FEATURES]=features(meta); meta=meta.set_index('curve_id',drop=False)
    params={}; diagnostic=[]
    for cid,g in bins.groupby('curve_id'):
        rec=dict(curve_id=cid,group=meta.loc[cid,'group'],phase=meta.loc[cid,'phase'])
        try:
            p,d=prototype(g.x.to_numpy(),g.y.to_numpy());params[cid]=p;rec.update(status='ok',parameters=json.dumps(p.tolist()),**d)
        except (ValueError,RuntimeError,np.linalg.LinAlgError) as e:rec.update(status='failed',error=str(e))
        diagnostic.append(rec)
    pd.DataFrame(diagnostic).to_csv(out/'prototype_diagnostics.csv',index=False)
    meta[['curve_id','source_author_year','DOI','group','phase','n_raw']+FEATURES].to_csv(out/'transfer_metadata.csv',index=False)
    records=[]; predictions=[]
    for cid,g in bins.groupby('curve_id'):
        t=meta.loc[cid]; train=meta[(meta.group!=t.group)&(meta.phase==t.phase)&meta.curve_id.isin(params)]
        if train.empty:raise RuntimeError('No training curves for held-out phase')
        x=g.x.to_numpy();y=g.y.to_numpy(); arr=np.array([hill(x,params[k]) for k in train.curve_id]); support_min=bins.groupby('curve_id').x.min();support_max=bins.groupby('curve_id').x.max()
        for method in METHODS:
            w=weights(train,t,method); pred=w@arr; e=pred-y
            assert np.all(np.diff(pred[np.argsort(x)])<=1e-10) and np.all((pred>=0)&(pred<=1))
            records.append(dict(curve_id=cid,group=t.group,phase=t.phase,method=method,n_train_curves=len(train),n_train_groups=train.group.nunique(),n_test_bins=len(x),n_metadata=int(t[FEATURES].notna().sum()),rmse=float(np.sqrt(np.mean(e**2))),mae=float(np.mean(abs(e))),bias=float(e.mean())))
            # Weighted fraction of training prototypes observed over query temperature; remaining weight extrapolates.
            coverage=w@((x[None,:]>=support_min.loc[train.curve_id].to_numpy()[:,None])&(x[None,:]<=support_max.loc[train.curve_id].to_numpy()[:,None]))
            for a,b,c,d in zip(x,y,pred,coverage):predictions.append(dict(curve_id=cid,group=t.group,method=method,x=a,y=b,prediction=c,training_support_weight=d))
    r=pd.DataFrame(records);r.to_csv(out/'transfer_scores.csv',index=False);pd.DataFrame(predictions).to_csv(out/'transfer_predictions.csv',index=False)
    src=r.groupby(['group','method']).rmse.median().rename('source_median_rmse').reset_index();src.to_csv(out/'transfer_source_scores.csv',index=False)
    summary=r.groupby('method').agg(n_curves=('curve_id','size'),n_groups=('group','nunique'),median_rmse=('rmse','median'),mean_curve_rmse=('rmse','mean'),median_mae=('mae','median')).reset_index().merge(src.groupby('method').source_median_rmse.mean().rename('source_balanced_mean').reset_index(),on='method');summary.to_csv(out/'transfer_summary.csv',index=False)
    paired_bootstrap(src).to_csv(out/'transfer_paired_bootstrap.csv',index=False)
    return dict(n_curves=len(meta),n_groups=meta.group.nunique(),n_prototypes=len(params),metadata_counts=meta[FEATURES].notna().sum().to_dict(),summary=summary.to_dict('records'))

def bounded_tails(bins,out):
    rows=[];predictions=[]
    for cid,g in bins.groupby('curve_id'):
        g=g.sort_values('x');x=g.x.to_numpy();y=g.y.to_numpy()
        for scheme in ('warm_tail','cold_tail'):
            test=split_mask(len(x),scheme); rec=dict(curve_id=cid,scheme=scheme,source_author_year=g.source_author_year.iloc[0])
            try:
                p,diag=prototype(x[~test],y[~test]);pred=hill(x[test],p);e=pred-y[test]
                rec.update(status='ok',rmse=float(np.sqrt(np.mean(e**2))),mae=float(np.mean(abs(e))),bias=float(e.mean()),parameters=json.dumps(p.tolist()),**diag)
                for a,b,c in zip(x[test],y[test],pred):predictions.append(dict(curve_id=cid,scheme=scheme,x=a,y=b,prediction=c))
            except (ValueError,RuntimeError,np.linalg.LinAlgError) as e:rec.update(status='failed',error=str(e))
            rows.append(rec)
    r=pd.DataFrame(rows);r.to_csv(out/'bounded_tail_fits.csv',index=False);pd.DataFrame(predictions).to_csv(out/'bounded_tail_predictions.csv',index=False)
    legacy=pd.read_csv(out/'tail_fits.csv'); legacy=legacy[(legacy.model=='hill_residual')&(legacy.status=='ok')]; paired=r[r.status=='ok'].merge(legacy[['curve_id','scheme','rmse']],on=['curve_id','scheme'],suffixes=('_bounded','_legacy')); paired.to_csv(out/'bounded_tail_paired.csv',index=False)
    summary=paired.groupby('scheme').agg(n_curves=('curve_id','size'),bounded_median=('rmse_bounded','median'),legacy_median=('rmse_legacy','median'),bounded_mean=('rmse_bounded','mean'),legacy_mean=('rmse_legacy','mean')).reset_index();summary.to_csv(out/'bounded_tail_summary.csv',index=False)
    return summary.to_dict('records')

def main():
    p=argparse.ArgumentParser();p.add_argument('--raw',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--workers',type=int,default=4);p.add_argument('--baseline',type=Path,help='Optional existing v0.2 results directory; otherwise regenerate screened bins from raw D001');p.add_argument('--skip-tails',action='store_true');a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    if a.workers<1:p.error('workers must be positive')
    d=get_dir(a.raw,1);m=pd.read_csv(d/'SFCCMetadata.csv',encoding='latin1'); base=a.baseline or a.out
    if not a.baseline:sfcc(a.raw,a.out)
    bins=pd.read_csv(base/'sfcc_binned_observations.csv');audit=pd.read_csv(base/'sfcc_curve_audit.csv');result=transfer(bins,m,audit,a.out)
    if not a.skip_tails:
        benchmark(bins,a.out,'tail',('warm_tail','cold_tail'),workers=a.workers)
        result['bounded_tail_comparison']=bounded_tails(bins,a.out)
    result.update(version='0.3.0',source_files={f:sha256(d/f) for f in ['SFCCData.csv','SFCCMetadata.csv']},baseline_files={f:sha256(base/f) for f in ['sfcc_binned_observations.csv','sfcc_curve_audit.csv']},environment=dict(python=sys.version,platform=platform.platform(),numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__),tails_run=not a.skip_tails)
    (a.out/'summary_v030.json').write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding='utf-8');print(json.dumps(result,indent=2,ensure_ascii=False))
if __name__=='__main__':main()
