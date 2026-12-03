"""Offline check of recorded accepted-substep ledgers (not full-field replay)."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd

def run(out):
    out=Path(out);cases=[];all_scores=[];all_metrics=[]
    for folder in (out,out/'patch60'):
        s=pd.read_csv(folder/'scores.csv');l=pd.read_csv(folder/'ledger.csv');all_scores.append(s);all_metrics.append(pd.read_csv(folder/'patch_metrics.csv'))
        for _,sc in s.iterrows():
            d=l[l.case==sc.case];assert len(d)==sc.accepted_substeps and np.all(np.diff(d.time_s)>0)
            assert abs(d.dt_s.sum()-sc.last_time_s)<1e-7 and abs(d.time_s.iloc[-1]-sc.last_time_s)<1e-7
            w=d.water_change-d.water_source-d[['water_left','water_right','water_bottom','water_top']].sum(axis=1)
            e=d.energy_change-d.heat_source-d[['heat_left','heat_right','heat_bottom','heat_top']].sum(axis=1)
            dw=float(np.max(np.abs(w.cumsum()-d.cumulative_water_residual_m2)));de=float(np.max(np.abs(e.cumsum()-d.cumulative_heat_residual_J_m)))
            assert dw<1e-10 and de<1e-4 and d.local_scaled.max()<1.01e-9
            cases.append(dict(case=sc.case,status=sc.status,last_time_s=sc.last_time_s,substeps=len(d),rejected_trials=int(sc.rejected_trials),max_local_scaled=float(d.local_scaled.max()),max_local_water=float(d.local_water.max()),max_local_heat=float(d.local_heat.max()),max_cum_water=float(d.cumulative_water_residual_m2.abs().max()),max_cum_heat=float(d.cumulative_heat_residual_J_m.abs().max()),offline_water_difference=dw,offline_heat_difference=de))
    d=pd.read_csv(out/'adaptive_freeze_ledger.csv');f=pd.read_csv(out/'adaptive_freeze_scores.csv');assert d.local_scaled.max()<1.01e-9
    for name,g in d.groupby('case'):
        assert np.all(np.diff(g.time_s)>0) and abs(g.dt_s.sum()-1200)<1e-7
        cases.append(dict(case='freeze_'+name,status='complete',last_time_s=1200,substeps=len(g),rejected_trials=int(f[f.case==name].rejected_trials.iloc[0]) if name!='reference_5s' else len(g)-240,max_local_scaled=float(g.local_scaled.max()),max_local_water=float(g.local_water.max()),max_local_heat=float(g.local_heat.max()),max_cum_water=float(g.cumulative_water_residual.abs().max()),max_cum_heat=float(g.cumulative_heat_residual.abs().max()),offline_water_difference=np.nan,offline_heat_difference=np.nan))
    ts=[]
    for file in ('adaptive_trace.csv','adaptive_freeze_trace.csv'):
        tr=pd.read_csv(out/file)
        for name,g in tr.groupby('case'):
            a=g[g.accepted];r=g[~g.accepted];assert len(a)>0 and a.ratio.max()<=1
            assert np.allclose(a.start_s.to_numpy()[1:],(a.start_s+a.dt_s).to_numpy()[:-1],rtol=0,atol=1e-8)
            ts.append(dict(case=name,source=file,accepted_trials=len(a),rejected_trials=len(r),accepted_substeps=2*len(a),max_accepted_ratio=float(a.ratio.max())))
    a=pd.DataFrame(cases);a.to_csv(out/'audit_cases.csv',index=False);pd.DataFrame(ts).to_csv(out/'adaptive_audit.csv',index=False)
    pd.concat(all_scores,ignore_index=True).to_csv(out/'combined_scores.csv',index=False);pd.concat(all_metrics,ignore_index=True).to_csv(out/'combined_metrics.csv',index=False)
    summary=dict(cases=len(a),complete=int((a.status=='complete').sum()),stopped=int((a.status=='stopped').sum()),accepted_substeps=int(a.substeps.sum()),rejected_trials=int(a.rejected_trials.sum()),max_local_scaled=float(a.max_local_scaled.max()),max_local_water=float(a.max_local_water.max()),max_local_heat=float(a.max_local_heat.max()),max_cumulative_water_m2=float(a.max_cum_water.max()),max_cumulative_heat_J_m=float(a.max_cum_heat.max()),max_accepted_ratio=max(x['max_accepted_ratio'] for x in ts),offline_water_difference=float(a.offline_water_difference.max()),offline_heat_difference=float(a.offline_heat_difference.max()))
    (out/'audit_summary.json').write_text(json.dumps(summary,indent=2)+'\n');print(summary,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);run(p.parse_args().out)
