"""Step doubling on a phase-crossing synthetic scenario, with fine-step comparison."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from .hydrothermal2d import Hydrothermal2D,Grid2D,WaterBoundary,Boundary,SIDES
from .pressure1d import PressureSoil
from .adaptive2d import integrate,ErrorControl
from .verify2d import local_audit

def run(out):
    out=Path(out);g=Grid2D(.3,.18,12,8);s=Hydrothermal2D(g,PressureSoil(ks=2e-6,impedance=5.));x,z=g.mesh;h=-1-z;t=np.full(g.shape,.5);end=1200.;rows=[];traces=[];scores=[]
    def forcing(time):
        top=.5-2.5*np.exp(-((g.x-.15)/.08)**2)
        return dict(water={'bottom':WaterBoundary('head',-.6,.5)},heat={'top':Boundary('temperature',top),'bottom':Boundary('temperature',.5)})
    def simulate(name,control=None):
        a,b=h.copy(),t.copy();w,_,_,_,_,H=s.soil.pressure_state(a,b);W0=w.sum()*g.volume;E0=H.sum()*g.volume;nw=ne=0.;n=0
        def cb(time,d,oldh,oldt,newh,newt,l,kw):
            nonlocal nw,ne,n
            n+=1;nw+=sum(l['water_'+side] for side in SIDES)+l['water_source'];ne+=sum(l['heat_'+side] for side in SIDES)+l['heat_source'];w,_,i,_,_,H=s.soil.pressure_state(newh,newt)
            audit=local_audit(s,oldh,oldt,newh,newt,d,kw);rows.append(dict(case=name,time_s=time,dt_s=d,min_T=float(newt.min()),ice_kg_m=float(i.sum()*g.volume*1000),water_L_m=nw*1000,cumulative_water_residual=float(w.sum()*g.volume-W0-nw),cumulative_heat_residual=float(H.sum()*g.volume-E0-ne),**audit))
        if control is None:
            rejected=0
            def advance(time,dt):
                nonlocal a,b,rejected
                kw=forcing(time+dt)
                try:c,d,l=s.step(a,b,dt,**kw)
                except RuntimeError:
                    if dt/2<.02:raise
                    rejected+=1;advance(time,dt/2);advance(time+dt/2,dt/2);return
                cb(time+dt,dt,a,b,c,d,l,kw);a,b=c,d
            for j in range(240):advance(j*5.,5.)
            ratio=np.nan
        else:
            a,b,tr=integrate(s,a,b,0,end,forcing,dt=120,min_dt=.02,max_dt=240,control=control,on_accept=cb,events=(600,));traces.extend(dict(case=name,**r) for r in tr);rejected=sum(not r['accepted'] for r in tr);ratio=max(r['ratio'] for r in tr if r['accepted'])
        return a,b,n,rejected,ratio
    ref=simulate('reference_5s');
    for name,scale in [('loose',1.),('tight',.25)]:
        c=ErrorControl(head=.02*scale,temperature=.02*scale,water=2e-4*scale,ice=2e-4*scale,relative=.001*scale);a,b,n,r,ratio=simulate(name,c)
        scores.append(dict(case=name,accepted_substeps=n,rejected_trials=r,max_ratio=ratio,head_RMSE=float(np.sqrt(np.mean((a-ref[0])**2))),T_RMSE=float(np.sqrt(np.mean((b-ref[1])**2))),min_T=float(b.min())))
    d=pd.DataFrame(rows);q=pd.DataFrame(scores);assert d.local_scaled.max()<1.01e-9 and q.max_ratio.max()<=1
    d.to_csv(out/'adaptive_freeze_ledger.csv',index=False);q.to_csv(out/'adaptive_freeze_scores.csv',index=False);pd.DataFrame(traces).to_csv(out/'adaptive_freeze_trace.csv',index=False);print(q.to_string(index=False),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);run(p.parse_args().out)
