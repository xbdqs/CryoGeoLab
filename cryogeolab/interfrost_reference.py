"""Read-only streaming parser for the supplied official InterFrost OOXML workbooks.
No spreadsheet application or optional Excel engine is required. Workbook cells,
not embedded chart caches, are authoritative. Preserve anonymous model IDs.
"""
import argparse, hashlib, io, json, re, zipfile
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
N='{http://schemas.openxmlformats.org/spreadsheetml/2006/main}'
RID='{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id'
GR={'TH2':[0,.03,.09,.15],'TH3':[.03,.06,.09,.15]}
MET={'TH2':{'1':'Tmin_C','2':'net_heat_out_W','3':'liquid_m3'},'TH3':{'1':'keq_m_s','3':'sensible_J','4_Pt1':'Pt1_C','4_Pt2':'Pt2_C'}}
UNITS={'Tmin_C':'°C','net_heat_out_W':'W','liquid_m3':'m³','keq_m_s':'m/s','sensible_J':'J','Pt1_C':'°C','Pt2_C':'°C'}
# Workbook uses MP instead of PM in some sheet names. Do not infer model identity.
PAT=re.compile(r'(TH[23])_[PM]{2}(1|2|3|4_Pt[12])_GrH([1-4])$')
def sha(b):return hashlib.sha256(b).hexdigest()
def read_rows(z, target, strings):
    with z.open(target) as f:
        for _,row in ET.iterparse(f,events=('end',)):
            if row.tag!=N+'row':continue
            d={}
            for c in row:
                if c.tag!=N+'c':continue
                v=c.find(N+'v')
                if v is None or v.text is None or c.get('t')=='e':continue
                col=re.sub(r'\d+','',c.get('r',''))
                if len(col)!=1 or not 'A'<=col<='Z':continue
                if c.get('t')=='s':value=strings[int(v.text)]
                else:
                    try:value=float(v.text)
                    except ValueError:value=v.text
                d[ord(col)-65]=value
            yield int(row.get('r')),d
            row.clear()
def parse_workbook(data, name):
    series={};inventory=[]
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        strings=[''.join(x.text or '' for x in s.iter(N+'t')) for s in ET.fromstring(z.read('xl/sharedStrings.xml'))]
        rel={x.get('Id'):x.get('Target') for x in ET.fromstring(z.read('xl/_rels/workbook.xml.rels'))}
        for s in ET.fromstring(z.read('xl/workbook.xml')).find(N+'sheets'):
            sheet=s.get('name'); match=PAT.fullmatch(sheet)
            if not match:inventory.append(dict(workbook=name,sheet=sheet,status='non-data sheet',pairs=0));continue
            proto,pm,idx=match.groups();metric=MET[proto][pm];gradient=GR[proto][int(idx)-1]
            target=rel[s.get(RID)];target=target.lstrip('/') if target.startswith('/') else 'xl/'+target
            pairs=[[] for _ in range(13)];orphan=[0]*13; header_anomaly=[]
            for row,d in read_rows(z,target,strings):
                if row==1:
                    for i in range(13):
                        if d.get(2*i)==f'Model {i+1} - Time' and d.get(2*i+1)==f'Model {i+1} - PM':continue
                        t,v=d.get(2*i),d.get(2*i+1)
                        if isinstance(t,float) and isinstance(v,float):
                            header_anomaly.append(f'Model {i+1}: numeric first row, column position inferred');pairs[i].append((t,v))
                        elif t is None and v is None:header_anomaly.append(f'Model {i+1}: empty header, column position inferred')
                        else:raise ValueError((sheet,i,d))
                    continue
                for i in range(13):
                    t,v=d.get(2*i),d.get(2*i+1)
                    if isinstance(t,float) and isinstance(v,float) and np.isfinite(t) and np.isfinite(v):pairs[i].append((t,v))
                    elif t is not None or v is not None:orphan[i]+=1
            inventory.append(dict(workbook=name,sheet=sheet,status='parsed',pairs=sum(map(len,pairs)),header_anomaly='; '.join(header_anomaly)))
            for i,p in enumerate(pairs):
                series[(proto,gradient,metric,i+1)]=(np.array(p,dtype=float).reshape(-1,2),sheet,orphan[i])
            print(sheet,sum(map(len,pairs)),flush=True)
    return series,inventory

def clean(a,metric):
    # Record anomalies; never discard finite values for disagreeing with our solver.
    if not len(a):return a,dict(negative_time=0,time_reversals=0,duplicate_time=0,invalid_value=0)
    invalid=(a[:,1]<0) if metric in ('keq_m_s','liquid_m3','sensible_J') else np.zeros(len(a),bool)
    # Zero conductivity is not compatible with the positive mobility floor; preserve in raw inventory but omit in analysis.
    if metric=='keq_m_s':invalid|=a[:,1]==0
    q=dict(negative_time=int((a[:,0]<0).sum()),time_reversals=int((np.diff(a[:,0])<0).sum()),duplicate_time=int(len(a)-len(np.unique(a[:,0]))),invalid_value=int(invalid.sum()))
    b=a[(a[:,0]>=0)&~invalid];
    if not len(b):return b,q
    b=b[np.argsort(b[:,0],kind='stable')]; times,idx,count=np.unique(b[:,0],return_index=True,return_counts=True)
    if np.any(count>1):b=np.column_stack([times,[np.median(b[j:j+k,1]) for j,k in zip(idx,count)]])
    return b,q

def interp(a,t):
    if len(a)<2:return np.full(len(t),np.nan)
    return np.interp(t,a[:,0],a[:,1],left=np.nan,right=np.nan)
def crossing(a,level,direction):
    if len(a)<2:return np.nan
    v=a[:,1]-level; hit=(v[1:]>=0)&(v[:-1]<0) if direction=='up' else (v[1:]<=0)&(v[:-1]>0)
    idx=np.flatnonzero(hit)
    if not len(idx):return np.nan
    i=idx[0];return float(a[i,0]+(a[i+1,0]-a[i,0])*(-v[i])/(v[i+1]-v[i]))
def run(data_zip,sim,out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True); figs=out/'figures';figs.mkdir(exist_ok=True)
    series={}; inventory=[]; sources=[]
    with zipfile.ZipFile(data_zip) as z:
        for name in z.namelist():
            if not name.lower().endswith(('.xlsx','.pdf')):continue
            data=z.read(name);sources.append(dict(name=name,bytes=len(data),sha256=sha(data)))
            if name.lower().endswith('.xlsx'):
                a,b=parse_workbook(data,name);series.update(a);inventory+=b
    assert len(series)==364, len(series) # 28 metric-gradient sheets x 13 models
    pd.DataFrame(sources).to_csv(out/'source_manifest.csv',index=False);pd.DataFrame(inventory).to_csv(out/'sheet_inventory.csv',index=False)
    cleaned={};qa=[];thresholds=[]
    for key,(a,sheet,orphan) in sorted(series.items()):
        proto,g,metric,model=key;b,q=clean(a,metric);cleaned[key]=b
        qa.append(dict(protocol=proto,gradient=g,metric=metric,model=model,sheet=sheet,raw_pairs=len(a),usable_pairs=len(b),orphan_cells_rows=orphan,start_s=b[0,0] if len(b) else np.nan,end_s=b[-1,0] if len(b) else np.nan,first_value=b[0,1] if len(b) else np.nan,last_value=b[-1,1] if len(b) else np.nan,**q))
        if metric in ('Tmin_C','keq_m_s') and len(b)>=2:
            # TH3 baseline = earliest positive value only if it is within 1800 s.
            valid=metric=='Tmin_C' or b[0,0]<=1800
            level=0 if metric=='Tmin_C' else b[0,1]*.001
            t=crossing(b,level,'up' if metric=='Tmin_C' else 'down') if valid else np.nan
            thresholds.append(dict(protocol=proto,gradient=g,model=f'Model {model}',metric=metric,baseline_time_s=b[0,0],threshold_value=level,threshold_s=t,observation_end_s=b[-1,0],status='crossed' if np.isfinite(t) else 'right_censored' if valid else 'baseline_unavailable'))
    pd.DataFrame(qa).to_csv(out/'series_qa.csv',index=False)
    sim=Path(sim);scores=pd.read_csv(sim/'combined_scores.csv'); metrics=pd.read_csv(sim/'combined_metrics.csv')
    compare=[];envelopes=[];aligned=[];summary=[]
    for s in scores.itertuples():
        gm=metrics[metrics.case==s.case].sort_values('time_s');t=gm.time_s.to_numpy();proto=s.protocol;g=float(s.gradient)
        for metric in MET[proto].values():
            y=gm[metric].to_numpy();rs=[]
            for model in range(1,14):
                a=cleaned[(proto,g,metric,model)];r=interp(a,t);rs.append(r);ok=np.isfinite(r)
                if ok.sum()<2:continue
                delta=y[ok]-r[ok];compare.append(dict(case=s.case,protocol=proto,gradient=g,metric=metric,model=model,n=int(ok.sum()),start_s=t[ok][0],end_s=t[ok][-1],rmse=float(np.sqrt(np.mean(delta**2))),bias=float(delta.mean()),mae=float(np.abs(delta).mean())))
                for ti,yi,ri in zip(t[ok],y[ok],r[ok]):aligned.append((s.case,proto,g,metric,model,ti,yi,ri))
            refs=np.array(rs);count=np.isfinite(refs).sum(axis=0);valid=count>=3
            med=np.full(len(t),np.nan);lo=med.copy();hi=med.copy();q25=med.copy();q75=med.copy()
            for j in np.flatnonzero(valid):
                v=refs[:,j];v=v[np.isfinite(v)];lo[j],q25[j],med[j],q75[j],hi[j]=np.quantile(v,[0,.25,.5,.75,1])
            # Primary window excludes t=0 (initial datum often missing) and fixes 12/24 h.
            use=valid&(t>0)&(t<=(43200 if proto=='TH2' else 86400));
            if use.any():
                d=y[use]-med[use];summary.append(dict(case=s.case,protocol=proto,gradient=g,metric=metric,n=int(use.sum()),min_models=int(count[use].min()),max_models=int(count[use].max()),rmse_median=float(np.sqrt(np.mean(d**2))),bias_median=float(d.mean()),within_range=float(np.mean((y[use]>=lo[use])&(y[use]<=hi[use]))),within_iqr=float(np.mean((y[use]>=q25[use])&(y[use]<=q75[use])))))
            for j in range(len(t)):envelopes.append((s.case,proto,g,metric,t[j],y[j],count[j],lo[j],q25[j],med[j],q75[j],hi[j]))
            if (proto=='TH2' and metric=='Tmin_C') or (proto=='TH3' and metric=='keq_m_s'):
                thresholds.append(dict(protocol=proto,gradient=g,model=s.case,metric=metric,baseline_time_s=t[0],threshold_value=0 if proto=='TH2' else y[0]*.001,threshold_s=crossing(np.column_stack([t,y]),0 if proto=='TH2' else y[0]*.001,'up' if proto=='TH2' else 'down'),observation_end_s=t[-1],status='crossed' if np.isfinite(s.threshold_s) else 'right_censored'))
    pd.DataFrame(compare).to_csv(out/'pairwise_scores.csv',index=False);pd.DataFrame(aligned,columns='case protocol gradient metric model time_s simulated reference'.split()).to_csv(out/'aligned_reference.csv',index=False)
    env=pd.DataFrame(envelopes,columns='case protocol gradient metric time_s simulated n_models min q25 median q75 max'.split());env.to_csv(out/'ensemble_timeseries.csv',index=False)
    pd.DataFrame(summary).to_csv(out/'ensemble_scores.csv',index=False);pd.DataFrame(thresholds).to_csv(out/'threshold_comparison.csv',index=False)
    for (proto,g,metric),r in env.groupby(['protocol','gradient','metric']):
        fig,ax=plt.subplots(figsize=(6.4,3.9));first=True
        for c,a in r.groupby('case'):
            x=a.time_s.to_numpy()/3600
            if first:
                ax.fill_between(x,a['min'].to_numpy(),a['max'].to_numpy(),alpha=.18,label='Reference range');ax.fill_between(x,a.q25.to_numpy(),a.q75.to_numpy(),alpha=.25,label='Reference IQR');ax.plot(x,a['median'].to_numpy(),'--',label='Reference median');first=False
            ax.plot(x,a.simulated.to_numpy(),label='CryoGeoLab '+re.search(r'\d+x\d+',c).group())
        if metric=='keq_m_s':ax.set_yscale('log')
        ax.set(xlabel='Time (h)',ylabel=f'{metric} ({UNITS[metric]})',title=f'{proto} · {100*g:g}%');ax.legend(fontsize=8,frameon=False);fig.tight_layout();name=f'{proto}_{100*g:g}_{metric}';fig.savefig(figs/(name+'.png'),dpi=170);fig.savefig(figs/(name+'.svg'));plt.close(fig)
    q=pd.DataFrame(qa);d=dict(raw_pairs=int(q.raw_pairs.sum()),usable_pairs=int(q.usable_pairs.sum()),slots=len(q),nonempty=int((q.usable_pairs>=2).sum()),paired_scores=len(compare),ensemble_scores=len(summary),figures=len(list(figs.glob('*.png'))),missing_metric='TH3_PM2: workbook PM2 sheet has no numeric data',sources=sources)
    (out/'summary.json').write_text(json.dumps(d,indent=2));print(d,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--sim',required=True);p.add_argument('--out',required=True);a=p.parse_args();run(a.data,a.sim,a.out)
