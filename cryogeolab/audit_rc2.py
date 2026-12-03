"""Offline snapshot and boundary ledger audit of all RC2 engineering/sweep cases."""
import argparse,json
from pathlib import Path
import numpy as np,pandas as pd

def audit(root):
    root=Path(root);records=[]
    dirs=sorted(p.parent for p in root.rglob('project.json') if (p.parent/'fields.csv').exists())
    for d in dirs:
        c=json.loads((d/'project.json').read_text());g=c['grid'];V=g['width']/g['nx']*g['height']/g['nz'];f=pd.read_csv(d/'fields.csv');m=pd.read_csv(d/'metrics.csv');l=pd.read_csv(d/'ledger.csv');zero=f[f.time_s==0];n=g['nx']*g['nz'];assert len(zero)==n
        H0=zero.enthalpy_J_m3.sum()*V;W0=zero.water.sum()*V
        assert np.all(np.diff(l.time_s)>0) and np.allclose(l.dt_s.cumsum(),l.time_s,rtol=0,atol=1e-7)
        for t,v in f.groupby('time_s'):
            assert len(v)==n and not v.duplicated(['x_m','z_m']).any()
            b=l[l.time_s<=t+1e-8];r=m[np.isclose(m.time_s,t,rtol=0,atol=1e-8)];assert len(r)==1;r=r.iloc[0]
            heat=v.enthalpy_J_m3.sum()*V-H0-b.boundary_heat.sum();water=v.water.sum()*V-W0-b.boundary_water.sum();
            records.append(dict(case=c['name'],time_s=t,water_residual_m2=water,heat_residual_J_m=heat,water_ledger_diff_m2=water-r.water_residual_m,heat_ledger_diff_J_m=heat-r.heat_residual_J))
    f=pd.DataFrame(records);assert len(dirs)==10;assert f.water_residual_m2.abs().max()<1e-9 and f.heat_residual_J_m.abs().max()<.02;assert f.water_ledger_diff_m2.abs().max()<1e-12 and f.heat_ledger_diff_J_m.abs().max()<1e-6
    f.to_csv(root/'audit_all_cases.csv',index=False);s=dict(cases=len(dirs),snapshots=len(f),**{k:float(f[k].abs().max()) for k in f.columns[2:]});(root/'audit_all_summary.json').write_text(json.dumps(s,indent=2));print(json.dumps(s,indent=2));return s
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root');a=p.parse_args();audit(a.root)
