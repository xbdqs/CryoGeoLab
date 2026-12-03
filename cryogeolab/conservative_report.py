"""Comparison on archived reference ensemble, geometry and independent datum checks."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np,pandas as pd
from scipy.integrate import quad
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .interfrost2d import InterFrost2D,N,RHO,G,BETA,saturation
from .interfrost_conservative import ConservativeInterFrost2D

def geometry():
    rows=[]
    for case,grids in [('TH2',[(36,12),(54,18),(72,24),(108,36)]),('TH3',[(24,24),(36,36),(48,48),(72,72)])]:
        for nx,nz in grids:
            m=InterFrost2D(case,.06,nx,nz);g=m.grid;mask=m.initial_temperature()<0;f=np.zeros(g.shape)
            for j,z in enumerate(g.z):
                zl,zu=z-g.dz/2,z+g.dz/2
                for i,x in enumerate(g.x):
                    xl,xu=x-g.dx/2,x+g.dx/2
                    if case=='TH2': area=max(0,min(xu,1+.333/2)-max(xl,1-.333/2))*max(0,min(zu,.5+.333/2)-max(zl,.5-.333/2))
                    else:
                        def length(y):
                            d=max(0,.5099**2-(y+.1)**2)**.5;e=max(0,.5099**2-(y-1.1)**2)**.5
                            return max(0,min(xu,.5+d)-max(xl,.5-d))+max(0,min(xu,.5+e)-max(xl,.5-e))
                        area=quad(length,zl,zu,epsabs=1e-12,limit=100)[0]
                    f[j,i]=area/g.volume
            exact=float(f.sum()*g.volume);num=float(mask.sum()*g.volume)
            t=m.initial_temperature();h=m.steady(t);k=m.metrics(h,t)['keq_m_s']
            rows.append(dict(protocol=case,nx=nx,nz=nz,exact_area_m2=exact,mask_area_m2=num,area_error_pct=100*(num-exact)/exact,misclassified_area_m2=float(abs(f-mask).sum()*g.volume),mixed_cells=int(((f>1e-8)&(f<1-1e-8)).sum()),initial_keq_m_s=k))
    return pd.DataFrame(rows)

def datum():
    a=ConservativeInterFrost2D('TH2',.03,18,6);b=ConservativeInterFrost2D('TH2',.03,18,6,1e6)
    t=a.initial_temperature();h=a.steady(t);rows=[]
    for i in range(12):
        ha,ta,d=a.step(h,t,60);hb,tb,e=b.step(h,t,60)
        # Reconstruct shifted residual directly from two distinct storage/flux evaluations, not solver row-operation.
        def residual(m):
            w,u=m.storage(h,t);v,z=m.storage(ha,ta);qx,qy,fx,fy,q,f=m.flux(ha,ta);fac=60/m.grid.volume
            return v-w-fac*RHO*m.net(qx,qy,q),z-u-fac*m.net(fx,fy,f)
        rm,re=residual(a);sm,se=residual(b)
        rows.append(dict(step=i+1,max_head_diff_m=float(abs(ha-hb).max()),max_T_diff_C=float(abs(ta-tb).max()),max_mass_residual_kg_m3=float(abs(rm).max()),max_energy_residual_J_m3=float(abs(re).max()),max_shifted_energy_residual_J_m3=float(abs(se).max()),max_shift_identity_error_J_m3=float(abs(se-re-1e6*rm).max())))
        h,t=ha,ta
    return pd.DataFrame(rows)

def main(out,ref):
    out=Path(out);ref=Path(ref);figs=out/'figures';figs.mkdir(exist_ok=True)
    scores=pd.concat([pd.read_csv(p/'scores.csv') for p in [out,out/'extra']],ignore_index=True);metrics=pd.concat([pd.read_csv(p/'metrics.csv') for p in [out,out/'extra']],ignore_index=True);led=pd.concat([pd.read_csv(p/'ledger.csv') for p in [out,out/'extra']],ignore_index=True)
    env=pd.read_csv(ref/'ensemble_timeseries.csv');th=pd.read_csv(ref/'threshold_comparison.csv');r=th[th.model.str.startswith('Model') & (th.status=='crossed')];old=th[~th.model.str.startswith('Model')]
    d0=pd.read_csv(ref/'datum_thresholds.csv');rows=[];thresholds=[];audit=[]
    for c in scores.itertuples():
        rg=r[(r.protocol==c.protocol)&np.isclose(r.gradient,c.gradient)];ts=rg.threshold_s.dropna()/3600
        base=old[(old.protocol==c.protocol)&np.isclose(old.gradient,c.gradient)&old.model.str.contains('36x12' if c.protocol=='TH2' else '24x24')];ext=d0[(d0.protocol==c.protocol)&np.isclose(d0.gradient,c.gradient)&np.isclose(d0.datum_K,273.15)];orig_h=base.threshold_s.iloc[0]/3600 if len(base) else np.nan;orig_h=ext.threshold_h.iloc[0] if len(ext) else orig_h;alt=d0[(d0.protocol==c.protocol)&np.isclose(d0.gradient,c.gradient)&(d0.datum_K==0)]
        thresholds.append(dict(case=c.case,protocol=c.protocol,gradient=c.gradient,threshold_h=c.threshold_s/3600,reference_n=len(ts),ref_min_h=ts.min(),ref_median_h=ts.median(),ref_max_h=ts.max(),original_h=orig_h,datum0_h=alt.threshold_h.iloc[0] if len(alt) else np.nan,within_reference=bool(len(ts) and ts.min()<=c.threshold_s/3600<=ts.max())))
        gm=metrics[metrics.case==c.case].sort_values('time_s');b=env[(env.protocol==c.protocol)&np.isclose(env.gradient,c.gradient)&env.case.str.contains('36x12' if c.protocol=='TH2' else '24x24')]
        for metric,a in b.groupby('metric'):
            a=a[(a.time_s>0)&(a.time_s<=(43200 if c.protocol=='TH2' else 86400))&(a.n_models>=3)&a.time_s.between(gm.time_s.min(),gm.time_s.max())];y=np.interp(a.time_s,gm.time_s,gm[metric]);v=a['median'].to_numpy();oldy=a.simulated.to_numpy();rows.append(dict(case=c.case,metric=metric,n=len(a),original_rmse=float(np.sqrt(np.mean((oldy-v)**2))),candidate_rmse=float(np.sqrt(np.mean((y-v)**2))),bias=float(np.mean(y-v)),fraction_in_range=float(np.mean((y>=a['min'])&(y<=a['max'])))))
            if metric not in ('Tmin_C','keq_m_s'):continue
            fig,ax=plt.subplots(figsize=(6.5,4));x=a.time_s.to_numpy()/3600;ax.fill_between(x,a['min'].to_numpy(),a['max'].to_numpy(),alpha=.18,label='Reference model range');ax.plot(x,v,'--',label='Reference median');ax.plot(x,oldy,label='Protocol solver (coarse)');ax.plot(x,y,label='Conservative candidate');ax.set(xlabel='Time (h)',ylabel=metric,title=f'{c.protocol}, {100*c.gradient:g}%, {c.nx}×{c.nz}');ax.legend(frameon=False,fontsize=8)
            if metric=='keq_m_s':ax.set_yscale('log')
            fig.tight_layout();p=figs/c.case;fig.savefig(str(p)+'.png',dpi=170);fig.savefig(str(p)+'.svg');plt.close(fig)
        l=led[led.case==c.case];dw=l.water_increment_m3-l.water_in_m3;de=l.heat_increment_J-l.heat_in_J
        audit.append(dict(case=c.case,steps=len(l),max_water_m3=dw.abs().max(),max_heat_J=de.abs().max(),cumulative_water_m3=dw.cumsum().abs().max(),cumulative_heat_J=de.cumsum().abs().max(),max_normalized_residual=l.max_residual.max()))
    for name,data in [('combined_scores',scores),('combined_metrics',metrics),('ensemble_scores',pd.DataFrame(rows)),('thresholds',pd.DataFrame(thresholds)),('audit',pd.DataFrame(audit)),('geometry',geometry()),('datum_invariance',datum())]:data.to_csv(out/(name+'.csv'),index=False)
    print(pd.DataFrame(thresholds).to_string(index=False));print(pd.DataFrame(audit).max(numeric_only=True).to_dict());print('geometry',pd.read_csv(out/'geometry.csv').to_string(index=False))
    a=pd.DataFrame(audit);d=pd.read_csv(out/'datum_invariance.csv')
    summary=dict(cases=len(scores),complete=int(scores.completed.sum()),steps=int(scores.steps.sum()),rejected=int(scores.rejected.sum()),comparison_rows=len(rows),audit_max={k:float(a[k].max()) for k in a.select_dtypes('number')},datum_diagnostic_max={k:float(d[k].max()) for k in d.select_dtypes('number')},reference_files_sha256={n:hashlib.sha256((ref/n).read_bytes()).hexdigest() for n in ['ensemble_timeseries.csv','threshold_comparison.csv','datum_thresholds.csv']})
    (out/'report_summary.json').write_text(json.dumps(summary,indent=2))
    if not scores.completed.all() or max(x['max_normalized_residual'] for x in audit)>2e-9:raise RuntimeError('incomplete or out-of-tolerance benchmark')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--ref',required=True);a=p.parse_args();main(a.out,a.ref)
