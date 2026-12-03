"""D001 multi-model benchmark; D012 conservative workbook audit."""
import argparse,json,platform,sys
from pathlib import Path
import numpy as np
import pandas as pd
import scipy
from .run import get_dir,sfcc,sha256
from .sfcc_models import MODELS,fit

def split_mask(n,scheme):
    if scheme=='interior':
        m=np.arange(n)%2==1;m[-1]=False
    else:
        k=max(2,int(np.ceil(n*.2)));m=np.zeros(n,dtype=bool)
        if scheme=='warm_tail':m[:k]=True
        elif scheme=='cold_tail':m[-k:]=True
        else:raise ValueError(scheme)
    return m

def _curve_task(task):
    idx,g,schemes=task;records=[];predictions=[]
    g=g.sort_values('x');x=g.x.to_numpy(float);y=g.y.to_numpy(float)
    for scheme in schemes:
        test=split_mask(len(g),scheme)
        if (~test).sum()<5 or test.sum()<2:continue
        for name,f in MODELS.items():
            rec=dict(curve_id=idx,source_author_year=g.source_author_year.iloc[0],phase=g.phase.iloc[0],scheme=scheme,model=name,n_train=int((~test).sum()),n_test=int(test.sum()))
            try:
                p=fit(name,x[~test],y[~test]);pred=f(x[test],p);e=pred-y[test]
                if not np.isfinite(pred).all():raise FloatingPointError('Nonfinite prediction')
                rec.update(status='ok',rmse=float(np.sqrt(np.mean(e**2))),mae=float(np.mean(abs(e))),bias=float(e.mean()),train_rmse=float(np.sqrt(np.mean((f(x[~test],p)-y[~test])**2))),parameters=json.dumps(p.tolist()))
                for a,b,c in zip(x[test],y[test],pred):predictions.append(dict(curve_id=idx,scheme=scheme,model=name,x=a,y=b,prediction=c))
            except (ValueError,RuntimeError,FloatingPointError) as e:rec.update(status='failed',error=str(e))
            records.append(rec)
    return records,predictions

def benchmark(bins,out,prefix,schemes=('interior',),workers=4):
    from concurrent.futures import ProcessPoolExecutor
    tasks=[(idx,g,schemes) for idx,g in bins.groupby('curve_id',sort=True)]
    records=[];predictions=[]
    if workers==1:
        results=map(_curve_task,tasks)
        for a,b in results:records.extend(a);predictions.extend(b)
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for a,b in pool.map(_curve_task,tasks,chunksize=2):records.extend(a);predictions.extend(b)
    r=pd.DataFrame(records);r.to_csv(out/f'{prefix}_fits.csv',index=False);pd.DataFrame(predictions).to_csv(out/f'{prefix}_predictions.csv',index=False)
    if r.empty:return []
    ok=r[r.status=='ok'].copy();counts=ok.groupby(['scheme','curve_id']).model.nunique().rename('n_models').reset_index();ok=ok.merge(counts,on=['scheme','curve_id']);ok=ok[ok.n_models==len(MODELS)]
    summary=ok.groupby(['scheme','model']).agg(n_curves=('curve_id','size'),n_source_groups=('source_author_year','nunique'),median_rmse=('rmse','median'),mean_curve_rmse=('rmse','mean'),median_mae=('mae','median'),median_bias=('bias','median')).reset_index()
    src=ok.groupby(['scheme','model','source_author_year']).rmse.median().rename('source_median_rmse').reset_index();src.to_csv(out/f'{prefix}_source_scores.csv',index=False)
    balanced=src.groupby(['scheme','model']).source_median_rmse.agg(source_balanced_mean='mean',source_balanced_median='median').reset_index();summary=summary.merge(balanced,on=['scheme','model']);summary.to_csv(out/f'{prefix}_summary.csv',index=False)
    ok['rank']=ok.groupby(['scheme','curve_id']).rmse.rank(method='average');ok.groupby(['scheme','model'])['rank'].mean().rename('mean_rank').reset_index().to_csv(out/f'{prefix}_ranks.csv',index=False)
    return summary.to_dict('records')

def audit_d012(root,out,workers=1):
    path=get_dir(root,12)/'data.xlsx';book=pd.ExcelFile(path);series=[];points=[];bins=[]
    for sheet in book.sheet_names:
        df=pd.read_excel(book,sheet,header=None)
        for col in range(df.shape[1]-1):
            a,b=df.iloc[:,col],df.iloc[:,col+1];headers=[(str(a.iloc[j]).strip().lower(),str(b.iloc[j]).strip().lower()) for j in range(min(3,len(df)))];h=next(((j,k,l) for j,(k,l) in enumerate(headers) if k in ('temperature','temperature[c]') and l in ('saturation','s_unfrozen_freeze')),None)
            if h is None:continue
            row,k,l=h;t=pd.to_numeric(a,errors='coerce');y=pd.to_numeric(b,errors='coerce');valid=t.notna()&y.notna();window=valid&(t<=-.05)&(t>=-20)&(y>=0)&(y<=1);cid=f'{sheet.replace(" ","")}_c{col+1:02d}'
            role='reference_candidate_unverified' if l=='saturation' and int(valid.sum())<100 else 'model_like_unverified'
            q=pd.DataFrame({'x':-t[window],'y':y[window]});q['bin']=np.floor(np.log10(q.x)*10+1e-10).astype(int);bb=q.groupby('bin').agg(x=('x','median'),y=('y','median'),n=('y','size')).reset_index();eligible=role=='reference_candidate_unverified' and len(bb)>=8 and bb.x.max()/bb.x.min()>=10
            series.append(dict(curve_id=cid,sheet=sheet,temperature_col=col+1,saturation_col=col+2,header_row=row+1,temperature_header=k,saturation_header=l,role=role,n_pairs=int(valid.sum()),n_window=int(window.sum()),n_outside_saturation=int((valid&((y<0)|(y>1))).sum()),n_bins=len(bb),min_T=float(t[valid].min()),max_T=float(t[valid].max()),min_y=float(y[valid].min()),max_y=float(y[valid].max()),eligible_provisional=bool(eligible)))
            for i in np.where(valid)[0]:points.append(dict(curve_id=cid,sheet=sheet,excel_row=int(i+1),temperature_C=float(t.iloc[i]),unfrozen_saturation=float(y.iloc[i]),role=role,in_window=bool(window.iloc[i])))
            if eligible:bb['curve_id']=cid;bb['source_author_year']='D012 provenance unverified';bb['phase']='unknown';bins.append(bb)
    a=pd.DataFrame(series);a.to_csv(out/'d012_series_audit.csv',index=False);pd.DataFrame(points).to_csv(out/'d012_points.csv',index=False)
    if bins:
        b=pd.concat(bins,ignore_index=True);b.to_csv(out/'d012_binned.csv',index=False);benchmark(b,out,'d012_provisional',('interior',),workers=workers)
    return dict(sheets=book.sheet_names,temperature_saturation_pairs=len(a),reference_candidates=int((a.role=='reference_candidate_unverified').sum()),model_like=int((a.role=='model_like_unverified').sum()),provisional_eligible=int(a.eligible_provisional.sum()),numeric_pairs=int(a.n_pairs.sum()),sha256=sha256(path),warning='Reference candidates are not confirmed observations or independent external validation. Saturation is not volumetric water content.')

def main():
    p=argparse.ArgumentParser();p.add_argument('--raw',required=True,type=Path);p.add_argument('--out',required=True,type=Path);p.add_argument('--workers',type=int,default=4);p.add_argument('--tails',action='store_true',help='Also test withheld warm and cold end bins');a=p.parse_args();
    if a.workers<1:p.error('--workers must be positive')
    a.out.mkdir(parents=True,exist_ok=True)
    base=sfcc(a.raw,a.out);b=pd.read_csv(a.out/'sfcc_binned_observations.csv');summary=benchmark(b,a.out,'d001_benchmark',('interior','warm_tail','cold_tail') if a.tails else ('interior',),workers=a.workers);d012=audit_d012(a.raw,a.out,a.workers)
    result=dict(version='0.2.0',baseline=base,benchmark=summary,d012=d012,environment=dict(python=sys.version,platform=platform.platform(),numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__))
    (a.out/'summary_v020.json').write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding='utf-8');print(json.dumps(result,indent=2,ensure_ascii=False))
if __name__=='__main__':main()
