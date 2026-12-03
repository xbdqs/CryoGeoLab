"""Keyed profile comparisons and deterministic summary for completed experiments."""
import argparse,json,hashlib,zipfile
from pathlib import Path
import numpy as np,pandas as pd

def main(out,archive):
    o=Path(out);s=pd.concat([pd.read_csv(o/'freeze_scores.csv'),pd.read_csv(o/'series_scores.csv')],ignore_index=True);p=pd.concat([pd.read_csv(o/'freeze_profiles.csv'),pd.read_csv(o/'series_profiles.csv')],ignore_index=True)
    keys=['scheme','cells','dt_s','order','width_C','impedance','mode','hours'];assert not s.duplicated(keys).any();g=s[s.status=='ok'];q=p[(p.dt_s==450)&(p.width_C==0)&(p.impedance==7)&(p['mode']=='adaptive')];rows=[]
    for (scheme,order),group in q.groupby(['scheme','order']):
        for n in (40,80,160,320):
            a=group[group.cells==n].sort_values('depth_m');b=group[group.cells==n*2].sort_values('depth_m')
            if len(a)!=n or len(b)!=2*n:continue
            row=dict(scheme=scheme,order=int(order),coarse=n,fine=n*2)
            for name in ('total_water','ice_equiv','temperature_C'):
                d=b[name].to_numpy().reshape(n,2).mean(1)-a[name].to_numpy();row[name+'_rmse']=float(np.sqrt(np.mean(d*d)));row[name+'_max_abs']=float(abs(d).max())
            rows.append(row)
    pd.DataFrame(rows).to_csv(o/'combined_refinement.csv',index=False)
    rows=[]
    for (scheme,n),group in q.groupby(['scheme','cells']):
        a=group[group.order==12].sort_values('depth_m');b=group[group.order==24].sort_values('depth_m')
        if len(a)!=n or len(b)!=n:continue
        d=b.total_water.to_numpy()-a.total_water.to_numpy();rows.append(dict(scheme=scheme,cells=int(n),order_a=12,order_b=24,total_water_rmse=float(np.sqrt(np.mean(d*d))),total_water_max_abs=float(abs(d).max())))
    pd.DataFrame(rows).to_csv(o/'quadrature_profile_comparison.csv',index=False)
    if str(archive).endswith('.zip'):
        with zipfile.ZipFile(archive) as z:raw=z.read('pressure_profiles.csv')
    else:raw=Path(archive).read_bytes()
    summary=dict(version='0.8.3',cases=len(s),success=len(g),failed=len(s)-len(g),max_water_residual_m=float(g.water_residual_m.abs().max()),max_relative_energy_residual=float(g.relative_energy_residual.max()),archived_profile_sha256=hashlib.sha256(raw).hexdigest(),profiles=len(p))
    (o/'full_summary_v083.json').write_text(json.dumps(summary,indent=2)+'\n');print(summary)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--archive',required=True);a=p.parse_args();main(a.out,a.archive)
