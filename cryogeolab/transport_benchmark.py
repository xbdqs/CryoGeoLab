"""D006/D007/D011 observed-data audits and temperature-domain benchmarks."""
import argparse,io,json,zipfile,hashlib,platform
from pathlib import Path
import numpy as np
import pandas as pd
import scipy
from scipy.integrate import quad
from .run import get_dir
from .thermal import EnthalpyCurve,RHO_W,L_F

def read_excel(z,n,sheet=0): return pd.read_excel(io.BytesIO(z.read(n)),sheet_name=sheet,header=None)
def write(df,out,name): df.to_csv(out/(name+'.csv'),index=False)
def hydraulic(raw,out):
    path=get_dir(raw,6)/'Hydraulic conductivity data.zip'; rows=[]
    with zipfile.ZipFile(path) as z:
        for name in z.namelist():
            if name.lower().endswith('.csv'):
                df=pd.read_csv(io.BytesIO(z.read(name)),header=None)
            elif 'silty clay' in name and name.endswith('.xlsx'): df=read_excel(z,name)
            else: continue
            a=df.iloc[:,:3].apply(pd.to_numeric,errors='coerce');a.columns=['T','reported_absolute','kr']
            for j,r in a.iterrows():
                if np.isfinite(r['T']) and r['T']<0 and np.isfinite(r.kr) and 0<r.kr<=1:
                    rows.append(dict(series=Path(name).stem,T_C=r['T'],x=-r['T'],kr=r.kr,log10_kr=np.log10(r.kr),anchor=bool(r.kr==1),source_row=j+1))
    d=pd.DataFrame(rows);write(d,out,'d006_relative_conductivity')
    # reference kr=1 is a reported normalization point, not an independent measurement.
    # all model forms anchored at x=0; fit log10 kr through origin, nonnegative slopes.
    funcs={'exponential':lambda x:x,'sqrt_exponential':lambda x:np.sqrt(x),'quadratic_exponential':lambda x:x*x,'log_power':lambda x:np.log1p(x/.1)}
    preds=[]
    for series,g in d[~d.anchor].groupby('series'):
        g=g.sort_values('x').reset_index(drop=True);n=len(g)
        for scheme in ['interior','warm_tail','cold_tail']:
            hold=max(1,int(np.ceil(n*.2)))
            inds=np.arange(n)
            test=(inds%2==1)&(inds<n-1) if scheme=='interior' else (inds<hold if scheme=='warm_tail' else inds>=n-hold)
            for model,f in funcs.items():
                X=f(g.x.to_numpy());y=g.log10_kr.to_numpy();b=max(0,-np.dot(X[~test],y[~test])/np.dot(X[~test],X[~test]));p=-b*X[test]
                for (_,r),yp in zip(g[test].iterrows(),p): preds.append(dict(series=series,scheme=scheme,model=model,x=r.x,observed=r.log10_kr,predicted=yp,coefficient=b,error=yp-r.log10_kr))
    p=pd.DataFrame(preds);write(p,out,'d006_predictions');scores=p.groupby(['series','scheme','model']).error.agg(rmse=lambda a:np.sqrt(np.mean(a*a)),mae=lambda a:np.mean(abs(a))).reset_index();write(scores,out,'d006_scores');s=scores.groupby(['scheme','model']).rmse.agg(['median','mean']).reset_index();write(s,out,'d006_summary');return d,s

def thermal(raw,out):
    zpath=get_dir(raw,7)/'mh76cs6krn-1.zip';rows=[]
    with zipfile.ZipFile(zpath) as z:
        for prop in ['thermal conductivity','heat capacity']:
            a=read_excel(z,'thermal parameters.xlsx',prop)
            for j in range(a.shape[1]):
                t=float(a.iloc[0,j]);vals=pd.to_numeric(a.iloc[1:,j],errors='coerce')
                for i,v in vals.items():
                    if np.isfinite(v) and v>0:rows.append(dict(property=prop,T_C=t,source_row=i+1,value=v))
    d=pd.DataFrame(rows);write(d,out,'d007_observations');s=d.groupby(['property','T_C']).value.agg(['count','mean','std','median','min','max']).reset_index();write(s,out,'d007_temperature_summary')
    # Frozen-only temperature-level holdout; rows are not assumed paired specimens.
    preds=[]
    for prop,g in s[s.T_C<0].groupby('property'):
        x=-g.T_C.to_numpy();y=g['mean'].to_numpy()
        for j in range(len(g)):
            train=np.arange(len(g))!=j
            for m,trans in [('constant',lambda x:np.zeros_like(x)),('linear',lambda x:x),('log',np.log),('sqrt',np.sqrt)]:
                X=trans(x);a=np.column_stack((np.ones(len(x)),X));p=np.linalg.lstsq(a[train],y[train],rcond=None)[0];yp=a[j]@p
                preds.append(dict(property=prop,T_C=-x[j],model=m,observed=y[j],predicted=yp,error=yp-y[j]))
    p=pd.DataFrame(preds);write(p,out,'d007_temperature_holdout');write(p.groupby(['property','model']).error.agg(rmse=lambda x:np.sqrt(np.mean(x*x)),mae=lambda x:np.mean(abs(x))).reset_index(),out,'d007_model_summary');return d,s

def salt(raw,out):
    path=get_dir(raw,11)/'Data.zip';rows=[];pore=[];inventory=[]
    with zipfile.ZipFile(path) as z:
        r=read_excel(z,'Data/0.Read Me.xlsx');write(r.rename(columns=r.iloc[0]).iloc[1:],out,'d011_provenance')
        for name in sorted(z.namelist()):
            if name.endswith('.xlsx'):
                a=read_excel(z,name);inventory.append(dict(member=name,rows=a.shape[0],cols=a.shape[1]))
        for name,stride,target in [('Data/8. SFCC.xlsx',2,rows),('Data/9. pore water content.xlsx',3,pore)]:
            a=read_excel(z,name)
            starts=a.index[a.iloc[:,0].eq('Temperature')].tolist()
            for ix,start in enumerate(starts):
                salt=a.iloc[start-2,0];soil=a.iloc[start-2,2];end=starts[ix+1]-2 if ix+1<len(starts) else len(a)
                for j in range(0,a.shape[1],stride):
                    c=float(a.iloc[start-1,j]); b=a.iloc[start+1:end,j:j+stride].apply(pd.to_numeric,errors='coerce').dropna()
                    for rid,v in b.iterrows():
                        row=dict(salt=salt,soil=soil,concentration_label=c,T_C=v.iloc[0],source_row=rid+1)
                        if stride==2:row['water_reported']=v.iloc[1]
                        else:row.update(capillary_reported=v.iloc[1],adsorbed_reported=v.iloc[2])
                        target.append(row)
    d=pd.DataFrame(rows);p=pd.DataFrame(pore);write(d,out,'d011_sfcc_observations');write(p,out,'d011_pore_observations');write(pd.DataFrame(inventory),out,'d011_workbook_inventory')
    merged=d.merge(p,on=['salt','soil','concentration_label','T_C','source_row'],validate='one_to_one');merged['closure_residual']=merged.capillary_reported+merged.adsorbed_reported-merged.water_reported;write(merged,out,'d011_pore_closure')
    # Descriptive loss relative to first five warm observations (protocol-based, not freezing point inference).
    stats=[]
    for key,g in d.groupby(['salt','soil','concentration_label']):
        g=g.sort_values('source_row');warm=g.water_reported.iloc[:5].mean();cold=g.iloc[-1];stats.append(dict(zip(['salt','soil','concentration_label'],key),n=len(g),warm_mean=warm,cold_T=cold.T_C,cold_water=cold.water_reported,cold_fraction_of_warm=cold.water_reported/warm))
    s=pd.DataFrame(stats);s['duplicate_control']=False
    for soil,g in d[d.concentration_label==0].groupby('soil'):
        sequences={}
        for salt_name,h in g.groupby('salt'):
            seq=tuple(map(tuple,h.sort_values('source_row')[['T_C','water_reported']].to_numpy()))
            if seq in sequences:s.loc[(s.soil==soil)&(s.salt==salt_name)&(s.concentration_label==0),'duplicate_control']=True
            else:sequences[seq]=salt_name
    write(s,out,'d011_salt_summary');return d,s,merged

def phase(raw,out):
    # D001 dataset explicitly uses volumetric water content, but basis is dry soil volume.
    # For that reason output latent energy per reference volume, NOT in-situ bulk volume.
    d=get_dir(raw,1);a=pd.read_csv(d/'SFCCData.csv',low_memory=False);m=pd.read_csv(d/'SFCCMetadata.csv',encoding='latin1').rename(columns={'Unnamed: 0':'index'}).set_index('index');rows=[]
    for idx,g in a.groupby('index'):
        meta=m.loc[idx];ph=str(meta.phase).strip().lower();ph={'freeze':'freezing','thaw':'thawing','thawnig':'thawing'}.get(ph,ph)
        if str(meta.Lab).strip().lower() not in ('lab',';lab') or ph not in ('freezing','thawing') or meta.corrected not in (0,1):continue
        t=g.temperature.to_numpy(float);y=g.volumetric_water_content.to_numpy(float)
        if np.any(y>1):continue
        good=np.isfinite(t)&np.isfinite(y)&(t>=-20)&(t<=-.05)&(y>=0)
        q=pd.DataFrame({'x':-t[good],'y':y[good]});q['bin']=np.floor(np.log10(q.x)*10+1e-10).astype(int);b=q.groupby('bin').median().sort_values('x',ascending=False)
        if len(b)<8 or b.x.max()/b.x.min()<10:continue
        T=-b.x.to_numpy();u=b.y.to_numpy();# monotone envelope, audit alteration explicitly
        um=np.maximum.accumulate(u);c=EnthalpyCurve(T,um,2e6);latent=RHO_W*L_F*(um[-1]-um[0]);integral=sum(quad(c.latent_capacity,lo,hi,epsabs=1e-5)[0] for lo,hi in zip(T[:-1],T[1:]));rows.append(dict(curve_id=idx,phase=ph,n_bins=len(b),T_min=T[0],T_max=T[-1],changed_bins=int(np.sum(um!=u)),max_adjustment=float(np.max(um-u)),latent_J_per_reference_m3=latent,integral_J_per_reference_m3=integral,closure_abs_error=abs(integral-latent)))
    r=pd.DataFrame(rows);write(r,out,'d001_latent_closure');return r

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--raw',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);args=ap.parse_args();o=args.out;o.mkdir(parents=True,exist_ok=True)
    h,hs=hydraulic(args.raw,o);t,ts=thermal(args.raw,o);d,s,p=salt(args.raw,o);e=phase(args.raw,o)
    paths=[get_dir(args.raw,6)/'Hydraulic conductivity data.zip',get_dir(args.raw,7)/'mh76cs6krn-1.zip',get_dir(args.raw,11)/'Data.zip',get_dir(args.raw,1)/'SFCCData.csv',get_dir(args.raw,1)/'SFCCMetadata.csv'];write(pd.DataFrame([dict(file=x.name,sha256=hashlib.sha256(x.read_bytes()).hexdigest(),md5=hashlib.md5(x.read_bytes()).hexdigest()) for x in paths]),o,'input_hashes')
    report=dict(version='0.5.0',d006_series=int(h.series.nunique()),d006_points=len(h),d006_nonanchor=int((~h.anchor).sum()),d007_points=len(t),d011_points=len(d),d011_curves=len(s),d011_distinct_curves=int((~s.duplicate_control).sum()),d011_pore_closure_max=float(p.closure_residual.abs().max()),d011_pore_matches=len(p),d011_pore_closure_mae=float(p.closure_residual.abs().mean()),d001_enthalpy_curves=len(e),d001_adjusted_curves=int((e.changed_bins>0).sum()),d001_max_energy_residual=float(e.closure_abs_error.max()),environment=dict(python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__))
    (o/'summary_v050.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
if __name__=='__main__':main()
