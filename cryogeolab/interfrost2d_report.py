"""Export standard PMs, plot simulations; optional normalized external comparison.
Reference input CSV columns protocol,gradient,metric,time_s,value,model. Gradient is fraction.
No reference data are generated here; only compare within shared temporal coverage.
"""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
PM={'TH2':{'PM1':'Tmin_C','PM2':'net_heat_out_W','PM3':'liquid_m3'},'TH3':{'PM1':'keq_m_s','PM2':'side_heat_out_W','PM3':'sensible_J','PM4_Pt1':'Pt1_C','PM4_Pt2':'Pt2_C'}}
LABEL={'Tmin_C':'Minimum temperature (°C)','net_heat_out_W':'Net heat out (W)','liquid_m3':'Liquid volume (m³)','keq_m_s':'Equivalent conductivity (m/s)','side_heat_out_W':'Conductive side heat out (W)','sensible_J':'Sensible heat, 0 K datum (J)','Pt1_C':'Pt1 temperature (°C)','Pt2_C':'Pt2 temperature (°C)'}
def report(out,reference=None):
    out=Path(out); f=out/'figures';f.mkdir(exist_ok=True);p=out/'performance_measures';p.mkdir(exist_ok=True)
    scores=pd.read_csv(out/'scores.csv');m=pd.read_csv(out/'metrics.csv');l=pd.read_csv(out/'ledger.csv');prof=pd.read_csv(out/'profiles.csv')
    for sub in ['extended0','extended3']:
        if (out/sub/'scores.csv').exists():
            se=pd.read_csv(out/sub/'scores.csv');ids=se.case.tolist();scores=pd.concat([scores[~scores.case.isin(ids)],se],ignore_index=True)
            for filename in ['metrics','ledger','profiles']:
                data=pd.read_csv(out/sub/(filename+'.csv'))
                if filename=='metrics':m=pd.concat([m[~m.case.isin(ids)],data],ignore_index=True)
                elif filename=='ledger':l=pd.concat([l[~l.case.isin(ids)],data],ignore_index=True)
                else:prof=pd.concat([prof[~prof.case.isin(ids)],data],ignore_index=True)
    scores.to_csv(out/'combined_scores.csv',index=False);m.to_csv(out/'combined_metrics.csv',index=False);l.to_csv(out/'combined_ledger.csv',index=False);prof.to_csv(out/'combined_profiles.csv',index=False)
    thresholds=[]
    for a in scores.itertuples():
        g=m[m.case==a.case];thresholds.append(dict(case=a.case,protocol=a.protocol,gradient=a.gradient,initial_keq_m_s=g.keq_m_s.iloc[0],final_keq_m_s=g.keq_m_s.iloc[-1],threshold_s=a.threshold_s,threshold_reached=bool(np.isfinite(a.threshold_s)),end_s=a.end_s))
    pd.DataFrame(thresholds).to_csv(out/'thresholds.csv',index=False)
    summary=[]
    for c,g in l.groupby('case'):
        wr=g.water_increment_m3-g.water_in_m3;er=g.heat_increment_J-g.heat_in_J
        summary.append(dict(case=c,water_local_max_m3=g.water_residual_m3.abs().max(),heat_step_max_J=g.heat_residual_J.abs().max(),water_cumulative_max_m3=wr.cumsum().abs().max(),heat_cumulative_max_J=er.cumsum().abs().max(),max_normalized=g.max_residual.max()))
    a=pd.DataFrame(summary);a.to_csv(out/'audit.csv',index=False)
    # Per-step residual records are not an independent recomputation of full spatial flux fields.
    assert a.max_normalized.max()<2e-9+1e-14
    def save(fig,name):
        fig.tight_layout();fig.savefig(f/(name+'.png'),dpi=170);fig.savefig(f/(name+'.svg'));plt.close(fig)
    for protocol,metrics in PM.items():
        sc=scores[scores.protocol==protocol]
        for pm,metric in metrics.items():
            fig,ax=plt.subplots(figsize=(6.2,3.8))
            for s in sc.itertuples():
                g=m[m.case==s.case].sort_values('time_s');label=f'{100*s.gradient:g}% ({s.nx}×{s.nz})'
                ax.plot(g.time_s/3600,g[metric],label=label)
                # Protocol asks for one file per metric and gradient. Grid suffix avoids overwriting refined runs.
                g[['time_s',metric]].to_csv(p/f'{protocol}_{pm}_GH{100*s.gradient:g}_{s.nx}x{s.nz}.txt',sep=';',header=False,index=False)
            if metric=='keq_m_s':ax.set_yscale('log')
            ax.set_xlabel('Time (h)');ax.set_ylabel(LABEL[metric]);ax.legend(fontsize=8,frameon=False);save(fig,f'{protocol}_{pm}')
    for protocol,gradient,nx in [('TH2',.09,36),('TH3',.03,24),('TH3',.09,24)]:
        sc=scores[(scores.protocol==protocol)&np.isclose(scores.gradient,gradient)&(scores.nx==nx)]
        if sc.empty:continue
        g=prof[prof.case==sc.iloc[0].case];time=g.time_s.max();g=g[g.time_s==time]
        z=g.pivot(index='y_m',columns='x_m',values='T_C');fig,ax=plt.subplots(figsize=(6,3.6));im=ax.pcolormesh(z.columns,z.index,z.values,shading='nearest',vmin=-5,vmax=5,cmap='coolwarm');fig.colorbar(im,ax=ax,label='Temperature (°C)');ax.set(xlabel='x (m)',ylabel='y (m)',aspect='equal',title=f'{protocol}, {gradient*100:g}%, {time/3600:g} h');save(fig,f'{protocol}_field_{gradient*100:g}')
    comparisons=[]
    if reference:
        ref=pd.read_csv(reference);required={'protocol','gradient','metric','time_s','value','model'}
        if not required.issubset(ref):raise ValueError(f'Required normalized columns: {sorted(required)}')
        for (protocol,gradient,metric,model),r in ref.groupby(['protocol','gradient','metric','model']):
            if protocol not in PM or metric not in PM[protocol].values():raise ValueError(f'unknown reference metric {protocol}/{metric}')
            for s in scores[(scores.protocol==protocol)&np.isclose(scores.gradient,gradient)].itertuples():
                g=m[m.case==s.case].sort_values('time_s');r2=r[np.isfinite(r.value)&r.time_s.between(g.time_s.min(),g.time_s.max())]
                if len(r2)==0:continue
                delta=np.interp(r2.time_s,g.time_s,g[metric])-r2.value
                comparisons.append(dict(case=s.case,model=model,metric=metric,n=len(delta),overlap_start_s=r2.time_s.min(),overlap_end_s=r2.time_s.max(),rmse=np.sqrt(np.mean(delta**2)),bias=np.mean(delta)))
        pd.DataFrame(comparisons).to_csv(out/'reference_comparison.csv',index=False)
    result=dict(cases=len(scores),completed=int(scores.completed.sum()),accepted_steps=len(l),rejected_steps=int(scores.rejected.sum()),max_water_step_residual_m3=float(a.water_local_max_m3.max()),max_heat_step_residual_J=float(a.heat_step_max_J.max()),max_cumulative_water_m3=float(a.water_cumulative_max_m3.max()),max_cumulative_heat_J=float(a.heat_cumulative_max_J.max()),max_normalized_residual=float(a.max_normalized.max()),reference_status='normalized reference compared' if comparisons else 'No external numerical reference curves compared')
    (out/'report_summary.json').write_text(json.dumps(result,indent=2));print(result)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--out',required=True);ap.add_argument('--reference');args=ap.parse_args();report(args.out,args.reference)
