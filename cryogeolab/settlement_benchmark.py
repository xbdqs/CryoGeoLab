"""D002/D003 settlement benchmark; reported stage targets, not derived 100-kPa targets."""
import argparse, json, zipfile, platform, io
from pathlib import Path
import numpy as np
import pandas as pd
import scipy
from scipy.optimize import lsq_linear
from scipy.stats import spearmanr
from .run import get_dir, sha256, settlement

DIRECT = {'strain-sigma_v','delta_h-sigma_v'}
FEATURES=['gravimetric_wc_init','frozen_bulk_density_rep','mass_fraction_of_fines_in_soil','LL','IP']
MODELS={'linear':lambda p:p/50.,'log':lambda p:np.log(p/50.),'log1p':lambda p:np.log1p(p/10.),'sqrt':lambda p:np.sqrt(p/50.)}

def num(x): return pd.to_numeric(x,errors='coerce')
def fit_stage(model,p,y):
    x=MODELS[model](np.asarray(p,float)); y=np.asarray(y,float)
    den=np.sum((x-x.mean())**2)
    if den<=0: raise ValueError('constant pressure')
    b=max(0.,np.sum((x-x.mean())*(y-y.mean()))/den)
    return y.mean()-b*x.mean(),b

def stage_predictions(s):
    rows=[]
    for tid,g in s.groupby('test_id'):
        g=g.sort_values('sigma_v'); p=g.sigma_v.to_numpy(); y=g.strain.to_numpy()
        for split,j in [('interior',len(g)-2),('high_load',len(g)-1),('low_load',0)]:
            keep=np.arange(len(g))!=j
            for m,fn in MODELS.items():
                a,b=fit_stage(m,p[keep],y[keep]); pred=float(a+b*fn(p[j]))
                rows.append(dict(test_id=tid,source_id=g.source_id.iloc[0],prim_source=g.prim_source.iloc[0],direct_origin=bool(g.direct_origin.iloc[0]),split=split,model=m,pressure_kpa=p[j],observed_pct=y[j],predicted_pct=pred,error_pp=pred-y[j],intercept=a,slope=b,n_train=int(keep.sum()),outside_0_100=bool(pred<0 or pred>100)))
    return pd.DataFrame(rows)

def summaries(q,keys):
    z=q.copy(); z['abs_error']=abs(z.error_pp); z['sq_error']=z.error_pp**2
    # Give each specimen equal weight regardless of loading-stage count.
    t=z.groupby(keys+['test_id','source_id'],as_index=False).agg(mae=('abs_error','mean'),mse=('sq_error','mean'))
    t['rmse']=np.sqrt(t.mse)
    r=t.groupby(keys,as_index=False).agg(tests=('test_id','size'),median_test_mae=('mae','median'),mean_test_mae=('mae','mean'),mean_test_rmse=('rmse','mean'),median_test_rmse=('rmse','median'))
    sr=t.groupby(keys+['source_id'],as_index=False).mae.mean().groupby(keys,as_index=False).agg(source_equal_mae=('mae','mean'),sources=('source_id','size'))
    return r.merge(sr,on=keys)

def design(train,test,mode):
    # Fit all preprocessing inside the outer training fold; no derived parameters.
    xtr=[np.log(train.sigma_v.to_numpy()/50.)]; xte=[np.log(test.sigma_v.to_numpy()/50.)]
    if mode!='pressure_only':
        fields=FEATURES[:2] if mode=='water_density' else FEATURES
        for f in fields:
            a=num(train[f]).to_numpy(float); b=num(test[f]).to_numpy(float)
            a[~np.isfinite(a)]=np.nan; b[~np.isfinite(b)]=np.nan
            if f=='gravimetric_wc_init':
                a=np.log1p(np.where(a>=0,a,np.nan)); b=np.log1p(np.where(b>=0,b,np.nan))
            med=np.nanmedian(a) if np.isfinite(a).any() else 0.
            xtr.extend([np.where(np.isfinite(a),a,med),~np.isfinite(a)])
            xte.extend([np.where(np.isfinite(b),b,med),~np.isfinite(b)])
        if mode=='index_properties':
            for c in ['Coarse-grained','Fine-grained','Peat']:
                xtr.append(train.soil_group.eq(c));xte.append(test.soil_group.eq(c))
    X=np.array(xtr,float).T; Z=np.array(xte,float).T
    mu=X.mean(0); sd=X.std(0); sd[sd<1e-12]=1.
    return np.column_stack([np.ones(len(X)),(X-mu)/sd]),np.column_stack([np.ones(len(Z)),(Z-mu)/sd])

def transfer_fold(train,test,model):
    w=1/train.groupby('test_id').test_id.transform('size').to_numpy(float);w=w/w.sum()
    y=train.strain.to_numpy(float)
    if model=='mean':return np.full(len(test),np.sum(w*y))
    X,Z=design(train,test,model); n=X.shape[1]
    # fixed 0.01 ridge on standardized features; no validation-fold tuning.
    reg=np.eye(n)*np.sqrt(.01);reg[0,0]=0
    A=np.vstack([X*np.sqrt(w[:,None]),reg]); b=np.r_[y*np.sqrt(w),np.zeros(n)]
    lo=np.full(n,-np.inf);lo[1]=0
    r=lsq_linear(A,b,bounds=(lo,np.full(n,np.inf)),tol=1e-10)
    if not r.success:raise RuntimeError(r.message)
    return Z@r.x

def transfer(s):
    rows=[]
    for group in ['source_id','prim_source']:
        for label in sorted(s[group].unique()):
            tr=s[s[group]!=label]; te=s[s[group]==label].copy()
            assert not set(tr.test_id)&set(te.test_id)
            supported=te.sigma_v.between(tr.sigma_v.min(),tr.sigma_v.max())
            for model in ['mean','pressure_only','water_density','index_properties']:
                pred=transfer_fold(tr,te,model)
                for (_,r),p,sup in zip(te.iterrows(),pred,supported):
                    rows.append(dict(grouping=group,held_out=label,model=model,test_id=r.test_id,source_id=r.source_id,prim_source=r.prim_source,pressure_kpa=r.sigma_v,observed_pct=r.strain,predicted_pct=p,error_pp=p-r.strain,pressure_supported=bool(sup),n_train_tests=tr.test_id.nunique(),outside_0_100=bool(p<0 or p>100)))
    return pd.DataFrame(rows)

def read_d003(root):
    for path in sorted(get_dir(root,3).glob('*.zip')):
        with zipfile.ZipFile(path) as z:
            if 'Dataset.tab' in z.namelist():
                b=pd.read_csv(z.open('Dataset.tab'),sep='\t');return b[num(b.Title).notna()].copy().assign(record_id=lambda x:num(x.Title).astype(int))
    raise FileNotFoundError('Dataset.tab')

def match_audit(a,s,b,match):
    aa=a.set_index('test_id'); bb=b.set_index('record_id'); out=[]; stages=[]
    uniques=match[match.status=='unique_depth_candidate']; counts=uniques.d002_candidate_ids.value_counts()
    for r in uniques.itertuples():
        tid=r.d002_candidate_ids; d=aa.loc[tid]; z=bb.loc[r.d003_record_id]; g=s[s.test_id==tid]
        wc=num(z.w0); den=num(z['ρf']); wc2=num(d.gravimetric_wc_init); den2=num(d.frozen_bulk_density_rep)
        diffs=[]; pressures=[]
        for j in range(1,8):
            p=num(z[f'P{j}']); y=num(z[f'S{j}'])
            if not np.isfinite(p) or not np.isfinite(y) or g.empty:continue
            near=g.iloc[np.argmin(abs(g.sigma_v.to_numpy()-p))]; delta=abs(near.sigma_v-p)
            if delta>max(.08,.005*p) or not np.isfinite(near.strain):continue
            err=100*y-near.strain;diffs.append(abs(err));pressures.append(delta)
            stages.append(dict(record_id=r.d003_record_id,test_id=tid,d003_stage=j,d003_pressure_kpa=p,d002_pressure_kpa=near.sigma_v,d003_strain_pct=100*y,d002_strain_pct=near.strain,delta_pp=err))
        one=counts[tid]==1
        dw=abs(wc-wc2);dd=abs(den-den2)
        # Conservative corroboration, not proof of identity. No destructive merging.
        conflict=(np.isfinite(dw) and dw>max(.5,.01*abs(wc2))) or (np.isfinite(dd) and dd>max(15,.01*abs(den2))) or (len(diffs)>0 and max(diffs)>1.)
        evidence=(len(diffs)>=2 and max(diffs)<=.5) or (np.isfinite(dw) and dw<=max(.5,.01*abs(wc2)) and np.isfinite(dd) and dd<=max(15,.01*abs(den2)))
        status='many_to_one' if not one else 'conflict_review' if conflict else 'corroborated_candidate' if evidence else 'insufficient_corroboration'
        out.append(dict(record_id=r.d003_record_id,test_id=tid,status=status,water_content_abs_diff_pp=dw,density_abs_diff_kg_m3=dd,paired_stages=len(diffs),max_abs_stage_diff_pp=max(diffs,default=np.nan)))
    return pd.DataFrame(out),pd.DataFrame(stages)

def hydro(b):
    rows=[]
    for r in b.to_dict('records'):
        for variable,cols,unit in [('k',[f'k{i}' for i in range(1,5)],'m/s'),('cv',[f'cv-P̅{i},{i+1}' for i in range(1,5)],'m2/s')]:
            for j,c in enumerate(cols,1):
                val=num(r[c]);
                if not np.isfinite(val) or val<=0:continue
                p=num(r[f'P{j}'] if variable=='k' else r[f'P̅{j},{j+1}'])
                rows.append(dict(record_id=r['record_id'],source=r['Datasource'],variable=variable,stage=j,pressure_kpa=p,value=val,unit=unit,test_type=r['Testtype']))
    return pd.DataFrame(rows)

def main():
    p=argparse.ArgumentParser();p.add_argument('--raw',type=Path,required=True);p.add_argument('--out',type=Path,required=True);args=p.parse_args(); run(args.raw,args.out)

def run(root,out):
    out.mkdir(parents=True,exist_ok=True); d=get_dir(root,2); a=pd.read_csv(d/'sample_details_with_derived_parameters.csv',encoding='latin1'); s=pd.read_csv(d/'thaw_settlement_test_result.csv'); b=read_d003(root)
    if not a.test_id.is_unique:raise ValueError('nonunique D002 test ID')
    x=s.merge(a[['test_id','prim_source','source_id','data_quality_flag','reported_test_result_type','soil_group']+FEATURES],on='test_id',validate='many_to_one'); x['direct_origin']=x.reported_test_result_type.isin(DIRECT)
    audits=[]; valid=[]
    for tid in a.test_id:
        g=x[x.test_id==tid].copy(); ar=a[a.test_id==tid].iloc[0]; reason=[]
        if ar.data_quality_flag!=2:reason.append('not_quality_2')
        if len(g)<3 or g.sigma_v.nunique()<3:reason.append('fewer_than_3_distinct_stages')
        if not np.isfinite(g[['sigma_v','strain']]).all().all() or (g.sigma_v<=0).any():reason.append('invalid_stage')
        if g.sigma_v.duplicated().any() or not g.sort_values('loading_step_number').sigma_v.is_monotonic_increasing:reason.append('nonincreasing_pressure')
        if ((g.strain<0)|(g.strain>=100)).any():reason.append('strain_outside_0_100')
        if (g.sort_values('sigma_v').strain.diff()<-.25).any():reason.append('nonmonotonic_strain_gt_0.25pp')
        direct=ar.reported_test_result_type in DIRECT
        audits.append(dict(test_id=tid,source_id=ar.source_id,prim_source=ar.prim_source,reported_type=ar.reported_test_result_type,quality=ar.data_quality_flag,n_stages=len(g),direct_origin=direct,eligible=not reason,primary=not reason and direct,reason=';'.join(reason)))
        if not reason:valid.append(g)
    audit=pd.DataFrame(audits); q=pd.concat(valid,ignore_index=True); primary=q[q.direct_origin].copy()
    audit.to_csv(out/'stage_audit.csv',index=False);q.to_csv(out/'eligible_stages.csv',index=False)
    fits=stage_predictions(q); fits.to_csv(out/'stage_predictions.csv',index=False)
    su=pd.concat([summaries(fits,['split','model']).assign(cohort='all_quality2'),summaries(fits[fits.direct_origin],['split','model']).assign(cohort='primary')]);su.to_csv(out/'stage_summary.csv',index=False)
    tr=transfer(primary);tr.to_csv(out/'transfer_predictions.csv',index=False)
    ts=pd.concat([summaries(tr,['grouping','model']).assign(scope='all'),summaries(tr[tr.pressure_supported],['grouping','model']).assign(scope='pressure_supported')]);ts.to_csv(out/'transfer_summary.csv',index=False)
    summaries(tr,['grouping','held_out','model']).to_csv(out/'transfer_fold_summary.csv',index=False)
    settlement(root,out); match=pd.read_csv(out/'settlement_overlap_candidates.csv'); ma,st=match_audit(a,s,b,match);ma.to_csv(out/'match_corroboration.csv',index=False);st.to_csv(out/'match_stage_pairs.csv',index=False)
    hy=hydro(b);hy.to_csv(out/'hydraulic_long.csv',index=False)
    hy_summary=hy.groupby('variable').agg(records=('record_id','nunique'),values=('value','size'),median=('value','median'),minimum=('value','min'),maximum=('value','max')).reset_index();hy_summary.to_csv(out/'hydraulic_summary.csv',index=False)
    # Aggregate to one value per D003 record before a descriptive association; no pooled stage pseudoreplication.
    hp=hy.groupby(['record_id','variable']).value.median().unstack(); hp=hp.join(b.set_index('record_id')[['Datasource','w0']]);hp.to_csv(out/'hydraulic_record_summary.csv'); assoc=[]
    for variable in ['k','cv']:
        if variable not in hp:continue
        v=hp[[variable,'w0']].apply(num).dropna();v=v[(v[variable]>0)&(v.w0>=0)];r,pv=spearmanr(np.log10(v[variable]),v.w0) if len(v)>2 else (np.nan,np.nan);assoc.append(dict(variable=variable,n=len(v),spearman_rho=float(r),nominal_p=float(pv)))
    pd.DataFrame(assoc).to_csv(out/'hydraulic_associations.csv',index=False)
    comp=['phase_change_strain','excess_water_strain','soil_compression_strain_at_100_kpa','total_strain_at_100_kpa']; c=a[['test_id','source_id','data_quality_flag']+comp].copy();c[comp]=c[comp].apply(num);c=c[np.isfinite(c[comp]).all(axis=1)].copy();c['closure_error_pp']=c[comp[:3]].sum(axis=1)-c[comp[3]];c.to_csv(out/'derived_component_audit.csv',index=False)
    paths=[d/'sample_details_with_derived_parameters.csv',d/'thaw_settlement_test_result.csv']+sorted(get_dir(root,3).glob('*.zip')); pd.DataFrame([dict(path=str(p.relative_to(root)),sha256=sha256(p)) for p in paths]).to_csv(out/'input_manifest.csv',index=False)
    summary=dict(d002_tests=len(a),d002_stages=len(s),d003_records=len(b),eligible_tests=q.test_id.nunique(),primary_tests=primary.test_id.nunique(),primary_stages=len(primary),primary_sources=primary.source_id.nunique(),primary_campaigns=primary.prim_source.nunique(),stage_tasks=len(fits),transfer_predictions=len(tr),match_status=ma.status.value_counts().to_dict(),paired_stages=len(st),derived_component_complete=len(c),derived_component_closure_max_pp=float(abs(c.closure_error_pp).max()),hydraulic=hy_summary.to_dict('records'),environment=dict(python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__))
    (out/'summary_v040.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding='utf-8'); print(json.dumps(summary,indent=2,ensure_ascii=False))
if __name__=='__main__':main()
