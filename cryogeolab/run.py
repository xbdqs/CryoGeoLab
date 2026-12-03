import argparse, hashlib, json, re, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from .models import MODELS, fit_model

def get_dir(root,n):
    p=list(root.glob(f'D{n:03d}_*'))
    if len(p)!=1: raise ValueError(f'Expected exactly one directory for D{n:03d}, found {p}')
    return p[0]

def sha256(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()

def audit(root,out):
    rows=[]; members=[]
    for f in sorted(root.rglob('*')):
        if not f.is_file(): continue
        rel=f.relative_to(root).as_posix(); item={'dataset':rel.split('/')[0],'path':rel,'bytes':f.stat().st_size,'sha256':sha256(f)}
        if f.suffix.lower()=='.zip':
            with zipfile.ZipFile(f) as z:
                item['archive_members']=len([i for i in z.infolist() if not i.is_dir()])
                for i in z.infolist():
                    if not i.is_dir(): members.append({'archive':rel,'member':i.filename,'bytes':i.file_size,'crc32':f'{i.CRC:08x}'})
        rows.append(item)
    pd.DataFrame(rows).to_csv(out/'raw_manifest.csv',index=False)
    pd.DataFrame(members).to_csv(out/'archive_members.csv',index=False)
    return {'outer_files':len(rows),'outer_bytes':sum(r['bytes'] for r in rows),'immediate_archive_members':len(members),'dataset_directories':len({r['dataset'] for r in rows})}

def sfcc(root,out):
    d=get_dir(root,1); data=pd.read_csv(d/'SFCCData.csv',low_memory=False); meta=pd.read_csv(d/'SFCCMetadata.csv',encoding='latin1').rename(columns={'Unnamed: 0':'index'})
    assert meta['index'].is_unique and set(data['index'])==set(meta['index'])
    meta=meta.set_index('index'); audits=[]; fits=[]; bins=[]
    for idx,g in data.groupby('index',sort=True):
        m=meta.loc[idx]; t=g.temperature.to_numpy(float); y=g.volumetric_water_content.to_numpy(float)
        # Primary baseline: reported lab, explicit freezing or thawing branch, documented conversion flag.
        phase=str(m.phase).strip().lower(); phase={'freeze':'freezing','thaw':'thawing','thawnig':'thawing'}.get(phase,phase)
        lab=str(m.Lab).strip().lower() in ('lab',';lab')
        # Keep all valid nonnegative values in audit. >1 is not automatically impossible on dry soil basis.
        valid=np.isfinite(t)&np.isfinite(y)&(t<=-.05)&(t>=-20)&(y>=0)
        q=pd.DataFrame({'x':-t[valid],'y':y[valid]}); q['bin']=np.floor(np.log10(q.x)*10+1e-10).astype(int)
        b=q.groupby('bin').agg(x=('x','median'),y=('y','median'),n=('y','size')).reset_index()
        reasons=[]
        if not lab: reasons.append('not_explicit_lab')
        if phase not in ('freezing','thawing'): reasons.append('not_explicit_single_branch')
        if m.corrected not in (0,1): reasons.append('conversion_flag_unknown')
        if len(b)<8: reasons.append('fewer_than_8_log_bins')
        if (y>1).any(): reasons.append('water_content_gt1_requires_source_review')
        if len(b) and b.x.max()/b.x.min()<10: reasons.append('less_than_one_decade_temperature_span')
        source=f'{m.author} | {m.year}'
        audits.append({'curve_id':idx,'source_author_year':source,'phase':phase,'lab_raw':m.Lab,'conversion_flag':m.corrected,'n_raw':len(g),'n_negative_water':int((y<0).sum()),'n_gt1':int((y>1).sum()),'n_valid_window':int(valid.sum()),'n_log_bins':len(b),'min_temperature':float(t.min()),'max_temperature':float(t.max()),'eligible':not reasons,'exclusion_reasons':';'.join(reasons)})
        if reasons: continue
        b['curve_id']=idx; b['source_author_year']=source; b['phase']=phase
        # Hold out alternate interior log-temperature bins, retaining the observed endpoints in training.
        test=np.arange(len(b))%2==1;test[-1]=False
        b['split']=np.where(test,'test','train');bins.append(b)
        x=b.x.to_numpy();v=b.y.to_numpy()
        for name,f in MODELS.items():
            rec={'curve_id':idx,'source_author_year':source,'phase':phase,'model':name,'n_train':int((~test).sum()),'n_test':int(test.sum())}
            try:
                p=fit_model(name,x[~test],v[~test]); pred=f(x[test],p);err=pred-v[test]
                rec.update(status='ok',rmse=float(np.sqrt(np.mean(err**2))),mae=float(np.mean(abs(err))),parameters=json.dumps(p.tolist()))
            except (RuntimeError,ValueError,FloatingPointError) as e: rec.update(status='failed',error=str(e))
            fits.append(rec)
    a=pd.DataFrame(audits);a.to_csv(out/'sfcc_curve_audit.csv',index=False)
    pd.concat(bins,ignore_index=True).to_csv(out/'sfcc_binned_observations.csv',index=False) if bins else None
    f=pd.DataFrame(fits);f.to_csv(out/'sfcc_baseline_fits.csv',index=False)
    good=f[f.status=='ok']; complete=good.groupby('curve_id').size(); good=good[good.curve_id.isin(complete[complete==len(MODELS)].index)]
    s=good.groupby('model').agg(n_curves=('curve_id','size'),median_rmse=('rmse','median'),mean_curve_rmse=('rmse','mean'),median_mae=('mae','median')).reset_index()
    s.to_csv(out/'sfcc_baseline_summary.csv',index=False)
    return {'rows':len(data),'curves':len(a),'top7_share':float(a.n_raw.nlargest(7).sum()/len(data)),'negative_water_rows':int(a.n_negative_water.sum()),'gt1_rows':int(a.n_gt1.sum()),'eligible_curves':int(a.eligible.sum()),'eligible_author_year_groups':int(a.loc[a.eligible,'source_author_year'].nunique()),'complete_model_curves':int(good.curve_id.nunique()),'fit_summary':s.to_dict('records')}

def norm(v): return re.sub(r'[^A-Z0-9]','',str(v).upper())

def settlement(root,out):
    d=get_dir(root,2); a=pd.read_csv(d/'sample_details_with_derived_parameters.csv',encoding='latin1'); steps=pd.read_csv(d/'thaw_settlement_test_result.csv')
    assert a.test_id.is_unique
    assert set(steps.test_id)<=set(a.test_id)
    zips=sorted(get_dir(root,3).glob('*.zip')); candidates=[z for z in zips if 'Dataset.tab' in zipfile.ZipFile(z).namelist()]; assert len(candidates)==1
    with zipfile.ZipFile(candidates[0]) as z: b=pd.read_csv(z.open('Dataset.tab'),sep='\t')
    # The first two records are metadata/header lines rather than tests.
    b=b[pd.to_numeric(b.Title,errors='coerce').notna()].copy();b['record_id']=b.Title.astype(int)
    rows=[]
    for _,r in b.iterrows():
        c=a[(a.source_id.map(norm)==norm(r.Datasource)) & (a.sample_name.map(norm)==norm(r.Sampleidentification))].copy()
        top=pd.to_numeric(r['Depth-top'],errors='coerce'); bottom=pd.to_numeric(r['Depth-bottom'],errors='coerce')
        c['depth_error']=np.maximum(abs(c.top-top),abs(c.bottom-bottom))
        within=c[c.depth_error<=.015+1e-10].sort_values('depth_error')
        status='unique_depth_candidate' if len(within)==1 else 'ambiguous_depth_candidates' if len(within)>1 else 'id_match_depth_disagrees_or_missing' if len(c) else 'no_source_id_match'
        rows.append({'d003_record_id':r.record_id,'d003_source':r.Datasource,'d003_sample':r.Sampleidentification,'d003_top':top,'d003_bottom':bottom,'status':status,'d002_candidate_ids':';'.join(within.test_id),'same_source_sample_ids':';'.join(c.test_id),'min_max_depth_error_m':c.depth_error.min() if len(c) else np.nan})
    matches=pd.DataFrame(rows); matches.to_csv(out/'settlement_overlap_candidates.csv',index=False)
    u=matches[matches.status=='unique_depth_candidate']; repeated=u.d002_candidate_ids.duplicated(keep=False);u[repeated].to_csv(out/'settlement_many_to_one_candidates.csv',index=False)
    # Audit directly observed stage at 100 kPa, separate from reported derived target.
    s=steps.copy(); s['strain_num']=pd.to_numeric(s.strain,errors='coerce');s['stress_num']=pd.to_numeric(s.sigma_v,errors='coerce')
    s=s[np.isclose(s.stress_num,100,atol=1e-8,rtol=0)&np.isfinite(s.strain_num)]
    s=s.merge(a[['test_id','source_id','data_quality_flag','total_strain_at_100_kpa']],on='test_id',validate='many_to_one');s.to_csv(out/'settlement_observed_100kpa.csv',index=False)
    return {'d002_tests':len(a),'d002_loading_rows':len(steps),'d003_actual_records':len(b),'match_status':matches.status.value_counts().to_dict(),'unique_candidates_in_many_to_one':int(repeated.sum()),'d002_tests_direct_100kpa':int(s.test_id.nunique()),'quality_counts':a.data_quality_flag.value_counts().to_dict(),'d002_reported_derived_100kpa_finite':int(np.isfinite(pd.to_numeric(a.total_strain_at_100_kpa,errors='coerce')).sum())}

def main():
    p=argparse.ArgumentParser();p.add_argument('--raw',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--skip-manifest',action='store_true');a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    result={}
    if not a.skip_manifest: result['manifest']=audit(a.raw,a.out)
    result['sfcc']=sfcc(a.raw,a.out);result['settlement']=settlement(a.raw,a.out)
    (a.out/'summary.json').write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding='utf-8'); print(json.dumps(result,indent=2,ensure_ascii=False))
if __name__=='__main__': main()
