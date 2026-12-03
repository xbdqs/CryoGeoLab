"""Compare face closures with fixed physics and controlled numerical settings."""
import argparse, json, math
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from scipy.integrate import quad
from .face_flux import FaceColumn
from .hydrothermal1d import Soil, Boundary
from .hydrothermal_benchmark import budget
SCHEMES=('harmonic','arithmetic','geometric','logarithmic','path','split_path')

def run_case(task):
    scheme,n,dt,order=task
    c=FaceColumn(.3,n,Soil(),scheme=scheme,order=order)
    w=np.full(n,.25);t=np.full(n,2.);diag=[];top=Boundary(-3);bottom=Boundary(2);elapsed=0.;maxw=float(w.max());minmargin=c.soil.saturated-maxw
    row=dict(scheme=scheme,cells=n,dt_s=dt,quadrature_order=order)
    try:
        for j in range(48*3600//dt):
            w,t,d=c.advance(w,t,dt,top,bottom);diag.append(d);elapsed+=dt;maxw=max(maxw,float(w.max()));minmargin=min(minmargin,c.soil.saturated-float(w.max()))
    except (RuntimeError,ValueError) as e:
        return dict(**row,status='failed',message=str(e),elapsed_h=elapsed/3600,max_accepted_water=maxw,min_saturation_margin=minmargin),[]
    l,i,h,k,H=c.soil.state(w,t);q,_,_=c.fluxes(w,t,top,bottom)
    row.update(status='ok',message='',elapsed_h=48.,max_accepted_water=maxw,min_saturation_margin=minmargin,upper_water_change_mm=float(np.sum(w[:n//2]-.25)*c.dz*1000),ice_equiv_mm=float(i.sum()*c.dz*1000),mean_T_C=float(t.mean()),max_final_water=float(w.max()),max_adjacent_head_difference_m=float(np.max(np.abs(np.diff(h)))),max_final_flux_m_s=float(np.max(np.abs(q))),**budget(diag))
    prof=[dict(scheme=scheme,cells=n,dt_s=dt,quadrature_order=order,depth_m=z,total_water=a,temperature_C=b,liquid_water=cc,ice_equiv=d) for z,a,b,cc,d in zip(c.z,w,t,l,i)]
    return row,prof

def local_flux():
    # Isothermal, no gravity: exact Kirchhoff integral for homogeneous soil.
    # Also test path integral convergence across a prescribed frozen/warm state.
    s=Soil();rows=[]
    for a,b in [(-.05,-.5),(-.2,-5.),(-.2,-100.),(-1.,-1000.)]:
        w=s.retention(np.array([a,b]));t=np.full(2,2.);ref=-quad(lambda h:float(s.state(np.array([s.retention(h)]),np.array([2.]))[3][0]),a,b,epsabs=1e-16,epsrel=1e-10)[0]/.1
        for scheme in SCHEMES:
            c=FaceColumn(.2,2,s,gravity=False,scheme=scheme);q=c.fluxes(w,t,Boundary(),Boundary())[0][1];rows.append(dict(head_left_m=a,head_right_m=b,scheme=scheme,reference_flux_m_s=ref,computed_flux_m_s=q,relative_error=abs(q-ref)/abs(ref)))
    return pd.DataFrame(rows)

def main(out,workers):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    tasks=[(s,n,900,12) for s in SCHEMES for n in (20,40,80,160)]
    tasks += [(s,n,450,12) for s in ('harmonic','geometric','logarithmic','path','split_path') for n in (80,160,320)]
    tasks += [(s,80,900,24) for s in ('path','split_path')]
    rows=[];prof=[]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for r,p in ex.map(run_case,tasks):
            rows.append(r);prof.extend(p);print(r['scheme'],r['cells'],r['dt_s'],r['quadrature_order'],r['status'],r.get('upper_water_change_mm'),flush=True)
    a=pd.DataFrame(rows);a.to_csv(out/'face_scores.csv',index=False);pd.DataFrame(prof).to_csv(out/'face_profiles.csv',index=False)
    loc=local_flux();loc.to_csv(out/'isothermal_face_reference.csv',index=False)
    good=a[a.status=='ok'];summary=dict(version='0.8.1',cases=len(a),success=len(good),failed=len(a)-len(good),max_water_residual_m=float(good.water_residual_m.abs().max()),max_relative_energy_residual=float(good.relative_energy_residual.max()),local_flux_median_relative_error=loc.groupby('scheme').relative_error.median().to_dict())
    (out/'summary_v081.json').write_text(json.dumps(summary,indent=2));print(summary,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--workers',type=int,default=4);a=p.parse_args();main(a.out,a.workers)
