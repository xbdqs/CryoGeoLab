"""Independent audit of CSV outputs (not the governing residual routine)."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd

def main(out):
    out=Path(out);p=pd.read_csv(out/'segregation_profiles.csv');s=pd.read_csv(out/'segregation_scores.csv');t=pd.read_csv(out/'segregation_trace.csv');h=pd.read_csv(out/'segregation_history.csv');r={}
    r['cases']=len(s);r['success']=int(s.status.eq('ok').sum());r['max_phase_mass_error']=float(abs(p.W_ref-p.liquid_ref-p.pore_ice_ref-p.segregated_ref).max());r['max_matrix_mass_error']=float(abs(p.matrix_W-p.liquid_ref-p.pore_ice_ref).max());r['max_segregated_ledger_error']=float(abs(p.grown_ref-p.lens_melted_ref-p.segregated_ref).max());r['max_volume_error']=float(abs(p[['solid','liquid','ice_volume','air']].sum(axis=1)-1).max());r['max_grain_error']=float(abs(p.J*p.solid-.55).max());r['max_ice_volume_error']=float(abs(p.J*p.ice_volume-p.ice_ref*1000/917).max());r['max_opening_error']=float(abs(p.J-p.matrix_J-p.segregated_ref*1000/917).max());r['max_height_decomposition_mm']=float(abs(h.height_change_mm-h.matrix_height_change_mm-h.opening_mm).max());r['min_air']=float(p.air.min());r['min_segregated']=float(p.segregated_ref.min());r['max_direct_water_residual_m']=float(abs(s.direct_water_residual_m).max());r['max_direct_enthalpy_residual_J_m2']=float(abs(s.direct_energy_residual_J_m2).max());r['max_accepted_ratio']=float(t.loc[t.accepted,'error_ratio'].max());r['max_snapshot_history_decrease']={}
    for k in ['grown_ref','lens_melted_ref','plastic','melted','peak_ice']:
        d=p.sort_values(['case','X_m','time_s']).groupby(['case','X_m'])[k].diff();r['max_snapshot_history_decrease'][k]=float(max(0,-d.min()))
    r['checks_pass']=bool(all(r[k]<1e-10 for k in ['max_phase_mass_error','max_matrix_mass_error','max_segregated_ledger_error','max_volume_error','max_grain_error','max_ice_volume_error','max_opening_error','max_height_decomposition_mm']) and r['min_air']>=0 and r['min_segregated']>=-1e-15 and r['max_direct_water_residual_m']<1e-8 and r['max_direct_enthalpy_residual_J_m2']<.1 and r['max_accepted_ratio']<=1 and max(r['max_snapshot_history_decrease'].values())<1e-12)
    (out/'audit_v092.json').write_text(json.dumps(r,indent=2));print(r)
    if not r['checks_pass']:raise RuntimeError('audit failed')
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--out',required=True);main(a.parse_args().out)
