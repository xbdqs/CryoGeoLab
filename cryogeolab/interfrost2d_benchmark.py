"""Run protocol cases; retain unsuccessful cases and output PM time series."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from .interfrost2d import InterFrost2D,saturation

def run(case,grad,nx,nz,dt,hours,datum=273.15):
    m=InterFrost2D(case,grad,nx,nz,datum);t=m.initial_temperature();h=m.steady(t);now=0.;end=hours*3600
    name=f'{case}_{grad*100:g}_{nx}x{nz}_dt{dt:g}_K{datum:g}'; rows=[];ledger=[];profiles=[];reject=0;failure=''
    def save():
        rows.append(dict(case=name,time_s=now,**m.metrics(h,t)))
        x,y=m.grid.mesh
        if now==0 or now==end or abs(now-6*3600)<1e-6:
            profiles.extend(dict(case=name,time_s=now,x_m=a,y_m=b,T_C=c,head_m=d,Sw=e) for a,b,c,d,e in zip(x.ravel(),y.ravel(),t.ravel(),h.ravel(),saturation(t).ravel()))
    save();target=min(1800.,end)
    while now<end-1e-7:
        d=min(dt,target-now);attempt=d
        while True:
            try:hn,tn,rec=m.step(h,t,attempt);break
            except RuntimeError as e:
                reject+=1;attempt/=2
                if attempt<.25: failure=str(e);break
        if failure:break
        now+=attempt;h,t=hn,tn;ledger.append(dict(case=name,time_s=now,**rec))
        if abs(now-target)<1e-6:
            save();target=min(target+1800,end)
            if abs(now/21600-round(now/21600))<1e-8: print(name,"progress_h",now/3600,"rejected",reject,flush=True)
    if failure and rows[-1]['time_s']!=now:save()
    r=pd.DataFrame(rows); threshold=0. if case=='TH2' else r.keq_m_s.iloc[0]*.001;v=r.Tmin_C if case=='TH2' else r.keq_m_s
    mask=v>=threshold if case=='TH2' else v<=threshold
    hit=np.flatnonzero(mask);cross=np.nan
    if len(hit):
        k=hit[0];cross=r.time_s.iloc[k] if k==0 else r.time_s.iloc[k-1]+(r.time_s.iloc[k]-r.time_s.iloc[k-1])*(threshold-v.iloc[k-1])/(v.iloc[k]-v.iloc[k-1])
    score=dict(case=name,protocol=case,gradient=grad,nx=nx,nz=nz,dt_s=dt,datum_K=datum,completed=not bool(failure),end_s=now,rejected=reject,steps=len(ledger),threshold_s=cross,initial_frozen_area_m2=float((m.initial_temperature()<0).sum()*m.grid.volume),**{f'final_{k}':v for k,v in m.metrics(h,t).items()},failure=failure)
    print(name, 'end_h',now/3600,'threshold_h',cross/3600,'Tmin',score['final_Tmin_C'],'Keq',score['final_keq_m_s'],'reject',reject,flush=True)
    return rows,ledger,profiles,score

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--quick',action='store_true');p.add_argument('--case',choices=['TH2','TH3']);p.add_argument('--gradient',type=float);p.add_argument('--nx',type=int);p.add_argument('--nz',type=int);p.add_argument('--dt',type=float,default=300);p.add_argument('--hours',type=float,default=12);args=p.parse_args();out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    if args.case: cases=[(args.case,args.gradient,args.nx,args.nz,args.dt,args.hours)]
    elif args.quick:cases=[('TH2',0.,18,6,300,1),('TH3',.09,12,12,300,1)]
    else: cases=[('TH2',v,36,12,300,12) for v in [0,.03,.09,.15]]+[('TH3',v,24,24,300,24) for v in [.03,.06,.09,.15]]+[('TH2',.03,54,18,150,12),('TH3',.06,36,36,150,24)]
    rr=[];ll=[];pp=[];ss=[]
    for c in cases:
        a,b,d,s=run(*c);rr+=a;ll+=b;pp+=d;ss.append(s)
        for name,rows in [('metrics',rr),('ledger',ll),('profiles',pp),('scores',ss)]:pd.DataFrame(rows).to_csv(out/(name+'.csv'),index=False)
    l=pd.DataFrame(ll); summary=dict(cases=len(ss),completed=sum(s['completed'] for s in ss),accepted_steps=len(ll),rejected_steps=sum(s['rejected'] for s in ss),max_water_residual_m3=float(l.water_residual_m3.abs().max()),max_heat_residual_J=float(l.heat_residual_J.abs().max()),max_local_normalized_residual=float(l.max_residual.max()),reference_status='official XLSX not retrieved; no inter-code quantitative validation')
    (out/'summary.json').write_text(json.dumps(summary,indent=2));print(summary)
if __name__=='__main__':main()
