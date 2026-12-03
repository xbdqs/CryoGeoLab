"""Run new model and preserve original comparison branch. No parameter fitting."""
import argparse,json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np,pandas as pd
from .interfrost_conservative import ConservativeInterFrost2D
from .interfrost2d import InterFrost2D,saturation

def run(c):
    case,grad,nx,nz,dt,hours,mode=c
    m=ConservativeInterFrost2D(case,grad,nx,nz) if mode=='conservative' else InterFrost2D(case,grad,nx,nz)
    name=f'{mode}_{case}_{grad*100:g}_{nx}x{nz}_dt{dt:g}'
    t=m.initial_temperature();h=m.steady(t);now=0.;end=hours*3600;rr=[];ll=[];pp=[];rej=0;failure=''
    def save():
        rr.append(dict(case=name,time_s=now,**m.metrics(h,t)))
        if now in (0,21600,end):
            x,y=m.grid.mesh
            pp.extend(dict(case=name,time_s=now,x_m=a,y_m=b,T_C=u,head_m=v,Sw=s) for a,b,u,v,s in zip(x.ravel(),y.ravel(),t.ravel(),h.ravel(),saturation(t).ravel()))
    save();target=min(1800.,end)
    while now<end-1e-7:
        step=min(dt,target-now)
        while True:
            try:hn,tn,rec=m.step(h,t,step);break
            except RuntimeError as e:
                rej+=1;step/=2
                if step<.25:failure=str(e);break
        if failure:break
        h,t=hn,tn;now+=step;ll.append(dict(case=name,time_s=now,**rec))
        if abs(now-target)<1e-6:
            save();target=min(target+1800,end)
            if abs(now%21600)<1e-6:print(name,now/3600,'h',flush=True)
    if rr[-1]['time_s']!=now:save()
    r=pd.DataFrame(rr);v=r.Tmin_C if case=='TH2' else r.keq_m_s;thr=0 if case=='TH2' else .001*v.iloc[0];hit=np.flatnonzero(v>=thr if case=='TH2' else v<=thr);cross=np.nan
    if len(hit):
        k=hit[0];cross=r.time_s.iloc[k] if k==0 else r.time_s.iloc[k-1]+(r.time_s.iloc[k]-r.time_s.iloc[k-1])*(thr-v.iloc[k-1])/(v.iloc[k]-v.iloc[k-1])
    sc=dict(case=name,protocol=case,gradient=grad,nx=nx,nz=nz,dt_s=dt,mode=mode,completed=not failure,end_s=now,threshold_s=cross,steps=len(ll),rejected=rej,failure=failure,**{'final_'+k:v for k,v in m.metrics(h,t).items()})
    print(sc,flush=True);return rr,ll,pp,sc

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--workers',type=int,default=4);p.add_argument('--quick',action='store_true');p.add_argument('--extra',action='store_true');a=p.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    cases=[('TH2',g,36,12,300,h,'conservative') for g,h in [(0.,48),(.03,36),(.09,24),(.15,24)]]+[('TH3',.06,24,24,300,48,'conservative'),('TH2',.09,54,18,150,24,'conservative')]
    if a.extra:cases=[('TH3',.06,36,36,150,48,'conservative'),('TH2',.15,54,18,150,24,'conservative')]
    if a.quick:cases=[('TH2',.03,12,4,300,1,'conservative')]
    rr=[];ll=[];pp=[];ss=[]
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for r,l,f,s in ex.map(run,cases):
            rr+=r;ll+=l;pp+=f;ss.append(s)
            for name,data in [('metrics',rr),('ledger',ll),('profiles',pp),('scores',ss)]:pd.DataFrame(data).to_csv(out/(name+'.csv'),index=False)
    l=pd.DataFrame(ll);summary=dict(cases=len(ss),completed=sum(s['completed'] for s in ss),steps=len(l),rejected=sum(s['rejected'] for s in ss),max_mass_residual_m3=float(l.water_residual_m3.abs().max()),max_energy_residual_J=float(l.heat_residual_J.abs().max()),max_normalized_residual=float(l.max_residual.max()));(out/'summary.json').write_text(json.dumps(summary,indent=2));print(summary)
if __name__=='__main__':main()
