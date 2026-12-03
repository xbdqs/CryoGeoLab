"""Finite secant sensitivity of early predicted observables; not Fisher information."""
from pathlib import Path
import argparse,json
import numpy as np
import pandas as pd
from .coupled_ice_benchmark import obs_data
ROOT=Path(__file__).resolve().parents[1]
def run(out,obs):
    out=Path(out);obs=Path(obs);p=pd.read_csv(out/'predictions.csv');h=pd.read_csv(out/'history.csv');_,_,he,u=obs_data(obs)
    ht=he.index[(he.index>0)&(he.index<=600)].to_numpy();ut=u.index[(u.index>0)&(u.index<=600)].to_numpy()
    def features(case):
        a=p[(p.case==case)&p.time_min.between(10,600)&p.elevation_mm.between(20,80)].sort_values(['time_min','elevation_mm']);b=h[h.case==case].sort_values('time_s');w=a.dropna(subset=['obs_theta_pct']);
        # equal group weights, scales as in objective; only use observed positions/times
        groups=[(a.pred_temperature_C.to_numpy(),.2),(w.pred_theta_pct.to_numpy(),5),(np.interp(ht*60,b.time_s,b.heave_mm),.5),(np.interp(ut*60,b.time_s,b.net_water_kg_m2),.5)]
        return np.concatenate([x/(scale*np.sqrt(len(x))) for x,scale in groups]),[len(x) for x,_ in groups]
    base,counts=features('base');cases=['air99','weight05','cross02','lowK','resistance'];names=['ceiling: 1 to .99','ice weight: 1 to .5','cross: .5 to .2','Ks: 2e-8 to 1e-8','resistance: 0 to 1e9 s'];A=np.column_stack([features(c)[0]-base for c in cases]);sv=np.linalg.svd(A,compute_uv=False);norm=np.linalg.norm(A,axis=0);cos=A.T@A/np.outer(norm,norm);pd.DataFrame(cos,index=names,columns=names).to_csv(out/'sensitivity_cosines.csv');pd.DataFrame({'parameter_perturbation':names,'weighted_prediction_change_norm':norm}).to_csv(out/'sensitivity_norms.csv',index=False);summary=dict(group_counts=counts,perturbations=names,singular_values=sv.tolist(),condition_number=float(sv[0]/sv[-1]),interpretation='Finite one-sided secants scaled by chosen perturbations and engineering weights; not statistical identifiability, no uncertainty likelihood.');(out/'sensitivity_summary.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--observations',default=str(ROOT/'results/v0931'));a=p.parse_args();run(a.out,a.observations)
