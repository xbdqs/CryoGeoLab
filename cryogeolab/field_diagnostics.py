"""Independent source-count and site-cluster diagnostics for v0.6."""
import argparse, hashlib, json, zipfile
from pathlib import Path
import pandas as pd
import numpy as np

def master_counts(path):
    partial=[]
    with zipfile.ZipFile(path) as z, z.open('all_observations.csv') as f:
        for a in pd.read_csv(f,usecols=['site_id','temperature'],chunksize=500000,dtype={'site_id':str}):
            partial.append(a.groupby('site_id',dropna=False).temperature.agg(master_rows='size',master_nonnull='count'))
    return pd.concat(partial).groupby(level=0).sum().reset_index().rename(columns={'site_id':'site'})

def main(raw,out):
    out=Path(out); path=Path(raw)/'D010_CanadaGroundTemperature/all_observations.zip'; m=master_counts(path); a=pd.read_csv(out/'canada_station_audit.csv',dtype={'site':str}); d=m.merge(a[['site','nonnull_temperature_values']],on='site',how='outer',indicator=True); d['nonnull_difference']=d.master_nonnull-d.nonnull_temperature_values; d.to_csv(out/'canada_master_count_comparison.csv',index=False)
    p=pd.read_csv(out/'physical_pair_candidates.csv'); s=pd.read_csv(out/'forward_site_scores.csv'); rows=[]; rng=np.random.default_rng(20261125)
    for ds,g in s.groupby('dataset'):
        w=g.pivot(index='site',columns='model',values='rmse_C'); v=(w.harmonic_transfer-w.deep_climatology).dropna().to_numpy(); n=len(v)
        ci=np.quantile(rng.choice(v,(5000,n),replace=True).mean(axis=1),[.025,.975]) if n>=10 else [np.nan,np.nan]
        q=p[p.dataset==ds]; rows.append({'dataset':ds,'sites':n,'harmonic_better_sites':int((v<0).sum()),'mean_delta_rmse_C':v.mean(),'bootstrap_site_low_C':ci[0],'bootstrap_site_high_C':ci[1],'physical_pair_count':len(q),'alpha_within_factor_two':int((q.log10_alpha_ratio.abs()<=np.log10(2)).sum())})
    pd.DataFrame(rows).to_csv(out/'field_diagnostics.csv',index=False)
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(8*1024*1024),b''): h.update(chunk)
    summary={'master_rows':int(m.master_rows.sum()),'master_nonnull':int(m.master_nonnull.sum()),'master_site_count':len(m),'sites_count_match':int((d.nonnull_difference==0).sum()),'master_sha256':h.hexdigest(),'counts_only_not_rowwise_value_comparison':True,'bootstrap':'5000 site resamples of fixed paired scores; not spatially blocked or retrained'}
    (out/'diagnostics_summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--raw',required=True);p.add_argument('--out',required=True);a=p.parse_args();main(a.raw,a.out)
