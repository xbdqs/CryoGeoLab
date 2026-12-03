"""Independent checkpoint audit of history and reference-volume mass closure."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd

def main(out):
    out=Path(out);p=pd.read_csv(out/'irreversible_profiles.csv');s=pd.read_csv(out/'irreversible_scores.csv');h=pd.read_csv(out/'irreversible_history.csv');tr=pd.read_csv(out/'irreversible_trace.csv');g=p.sort_values('time_s').groupby(['case','X_m']);w=[]
    for case,d in h.groupby('case'):
        r=s[s.case==case].iloc[0];d=d.sort_values('time_s');w.append(dict(case=case,status=r.status,checkpoint_storage_change_m=(d.water_mm.iloc[-1]-d.water_mm.iloc[0])/1000,integrated_boundary_m=r.water_boundary_m,closure_m=(d.water_mm.iloc[-1]-d.water_mm.iloc[0])/1000-r.water_boundary_m,final_ice_mm=d.ice_mm.iloc[-1],min_permanent_increment_mm=d.permanent_shortening_mm.diff().min()))
    ww=pd.DataFrame(w);ww.to_csv(out/'independent_mass_audit.csv',index=False)
    coeff=p.case.map(s.set_index('case').coefficient);a=dict(max_water_phase_error=float(abs(p.W_ref-p.liquid_ref-p.ice_ref).max()),max_solid_volume_error=float(abs(p.J*p.solid-.55).max()),max_water_volume_error=float(abs(p.W_ref-p.J*(p.liquid+.917*p.ice_volume)).max()),max_history_law_error=float(abs(p.plastic-coeff*p.melted).max()),min_plastic_increment=float(g.plastic.diff().min()),min_melt_increment=float(g.melted.diff().min()),min_peak_increment=float(g.peak_ice.diff().min()),min_peak_minus_current=float((p.peak_ice-p.ice_ref).min()),max_checkpoint_mass_error_m=float(ww.loc[ww.status=='ok','closure_m'].abs().max()),accepted_max_error=float(tr.loc[tr.accepted,'error_ratio'].max()),rejection_reasons={k:int(v) for k,v in tr.loc[~tr.accepted,'reason'].value_counts().items()});(out/'audit_v091.json').write_text(json.dumps(a,indent=2));print(a)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--out',required=True);main(ap.parse_args().out)
