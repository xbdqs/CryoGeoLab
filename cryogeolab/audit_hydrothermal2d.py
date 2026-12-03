"""Offline audit: independent storage algebra, snapshot integrals and ledger increments.
Not a reconstruction of every local face flux at every accepted step."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd

def audit(out):
    out=Path(out);p=pd.read_csv(out/'profiles.csv');d=pd.read_csv(out/'ledger.csv');c=pd.read_csv(out/'config.csv');s=pd.read_csv(out/'scores.csv');rows=[]
    assert set(p.case)==set(d.case)==set(c.case)==set(s.case)
    for cfg in c.to_dict('records'):
        name=cfg['case'];a=p[p.case==name];b=d[d.case==name].sort_values('step');v=cfg['width']*cfg['height']/(cfg['nx']*cfg['nz']);h=a.head_m.to_numpy();t=a.temperature_C.to_numpy();hl=h+333700/(9.80665*273.15)*np.minimum(t,0)
        def storage(h):return cfg['residual']+(cfg['saturated']-cfg['residual'])*(1+(cfg['alpha']*np.maximum(-h,0))**cfg['n'])**(-(1-1/cfg['n']))+cfg['specific_storage']*np.maximum(h,0)
        w,l=storage(h),storage(hl);ice=w-l;H=cfg['capacity']*t+333700000*l
        assert np.isfinite(np.r_[w,l,ice,H]).all() and ice.min()>=-1e-12
        wa=float(np.max(np.abs(w-a.water)));la=float(np.max(np.abs(l-a.liquid)));ia=float(np.max(np.abs(ice-a.ice_equivalent)));ha=float(np.max(np.abs(H-a.H_J_m3)))
        assert len(b)==int(s[s.case==name].accepted.iloc[0]);assert np.allclose(np.cumsum(b.dt_s),b.time_s,atol=1e-9) and np.isclose(b.time_s.iloc[-1],cfg['end_s'])
        sides=('left','right','bottom','top');win=b[[f'water_{q}' for q in sides]].sum(axis=1)+b.water_source;ein=b[[f'heat_{q}' for q in sides]].sum(axis=1)+b.heat_source
        dw=np.diff(np.r_[b.initial_water_m2.iloc[0],b.water_m2]);de=np.diff(np.r_[b.initial_energy_J_m.iloc[0],b.energy_J_m]);wr=float(np.max(np.abs(dw-win)));er=float(np.max(np.abs(de-ein)))
        wc=float(np.max(np.abs(b.water_m2-b.initial_water_m2-win.cumsum())));ec=float(np.max(np.abs(b.energy_J_m-b.initial_energy_J_m-ein.cumsum())))
        ws=es=0.
        for time,f in a.groupby('time_s'):
            assert len(f)==cfg['nx']*cfg['nz'] and not f.duplicated(['ix','iz']).any()
            ref=b[np.isclose(b.time_s,time)]
            wt=b.initial_water_m2.iloc[0] if time==0 else ref.water_m2.iloc[0];et=b.initial_energy_J_m.iloc[0] if time==0 else ref.energy_J_m.iloc[0]
            ws=max(ws,abs(f.water.sum()*v-wt));es=max(es,abs(f.H_J_m3.sum()*v-et))
        row=dict(case=name,max_water_reconstruction=wa,max_liquid_reconstruction=la,max_ice_reconstruction=ia,max_enthalpy_reconstruction_J_m3=ha,max_step_water_m2=wr,max_step_heat_J_m=er,max_cumulative_water_m2=wc,max_cumulative_heat_J_m=ec,max_snapshot_water_m2=ws,max_snapshot_heat_J_m=es,max_scaled_cell_residual=float(b.max_residual.max()))
        rows.append(row)
        assert max(wa,la,ia)<1e-10 and ha<1e-4 and wr<1e-8 and wc<1e-7 and er<.01 and ec<.1 and ws<1e-10 and es<1e-5 and b.max_residual.max()<1e-9,row
    r=pd.DataFrame(rows);r.to_csv(out/'audit.csv',index=False);summary={k:float(r[k].max()) for k in r if k!='case'};summary['passed']=True;(out/'audit_v0941.json').write_text(json.dumps(summary,indent=2)+'\n');print(summary)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);audit(p.parse_args().out)
