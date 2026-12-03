"""Evaluate datum sensitivity on the SAME reference ensemble time grid.
No parameter optimization. Reference ranges are not confidence intervals.
"""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def main(out):
    out=Path(out);env=pd.read_csv(out/'ensemble_timeseries.csv');th=pd.read_csv(out/'threshold_comparison.csv');r=th[th.model.str.startswith('Model')];base=th[~th.model.str.startswith('Model')];rows=[];threshold=[];logrows=[]
    for name,grp in env[env.metric=='keq_m_s'].groupby('case'):
        ok=grp[(grp.time_s>0)&(grp.time_s<=86400)&(grp.n_models>=3)&(grp.simulated>0)&(grp['median']>0)]
        logrows.append(dict(case=name,n=len(ok),log10_rmse=float(np.sqrt(np.mean((np.log10(ok.simulated)-np.log10(ok['median']))**2))),log10_bias=float(np.mean(np.log10(ok.simulated)-np.log10(ok['median'])))))
    pd.DataFrame(logrows).to_csv(out/'conductivity_log_scores.csv',index=False)
    for dirname in ('datum0','datum_th3'):
        d=out/dirname;s=pd.read_csv(d/'combined_scores.csv');m=pd.read_csv(d/'combined_metrics.csv')
        for c in s.itertuples():
            rg=r[(r.protocol==c.protocol)&(r.gradient==c.gradient)];rg=rg[rg.status=='crossed']; t=rg.threshold_s.dropna()/3600
            threshold.append(dict(case=c.case,protocol=c.protocol,gradient=c.gradient,datum_K=c.datum_K,threshold_h=c.threshold_s/3600,end_h=c.end_s/3600,reference_crossed=len(t),ref_min_h=t.min(),ref_median_h=t.median(),ref_max_h=t.max(),within_reference_range=bool(len(t) and t.min()<=c.threshold_s/3600<=t.max())))
            gm=m[m.case==c.case].sort_values('time_s');b=env[(env.protocol==c.protocol)&(env.gradient==c.gradient)&env.case.str.contains('36x12' if c.protocol=='TH2' else '24x24')]
            for metric,a in b.groupby('metric'):
                a=a[(a.time_s>0)&(a.time_s<=(43200 if c.protocol=='TH2' else 86400))&(a.n_models>=3)&a.time_s.between(gm.time_s.min(),gm.time_s.max())];y=np.interp(a.time_s,gm.time_s,gm[metric]);ref=a['median'].to_numpy();old=a.simulated.to_numpy()
                rows.append(dict(case=c.case,protocol=c.protocol,gradient=c.gradient,datum_K=c.datum_K,metric=metric,n=len(a),base_rmse=float(np.sqrt(np.mean((old-ref)**2))),alternative_rmse=float(np.sqrt(np.mean((y-ref)**2))),alternative_bias=float(np.mean(y-ref)),alternative_within_range=float(np.mean((y>=a['min'])&(y<=a['max'])))))
                if metric not in ('Tmin_C','keq_m_s','net_heat_out_W'):continue
                fig,ax=plt.subplots(figsize=(6.6,4));x=a.time_s.to_numpy()/3600;ax.fill_between(x,a['min'].to_numpy(),a['max'].to_numpy(),alpha=.17,label='Reference range');ax.plot(x,ref,'--',label='Reference median');ax.plot(x,old,label='Original 273.15 K datum');ax.plot(x,y,label=f'Alternative {c.datum_K:g} K offset');ax.set(xlabel='Time (h)',ylabel=metric,title=f'{c.protocol} · {100*c.gradient:g}%');ax.legend(fontsize=8,frameon=False)
                if metric=='keq_m_s':ax.set_yscale('log')
                fig.tight_layout();p=out/'figures'/f'Datum_{c.protocol}_{100*c.gradient:g}_{c.datum_K:g}_{metric}';fig.savefig(str(p)+'.png',dpi=170);fig.savefig(str(p)+'.svg');plt.close(fig)
    pd.DataFrame(rows).to_csv(out/'datum_scores.csv',index=False);pd.DataFrame(threshold).to_csv(out/'datum_thresholds.csv',index=False)
    # TH2 threshold comparison; same grid, different datum; reference ranges from full available traces.
    fig,ax=plt.subplots(figsize=(6.3,4.1));x=np.array([0,3,9,15]);a=r[r.protocol=='TH2'].groupby('gradient').threshold_s.agg(['min','median','max']).reindex(x/100)/3600;ax.fill_between(x,a['min'].to_numpy(),a['max'].to_numpy(),alpha=.18,label='13-model range');ax.plot(x,a['median'],'--o',label='Reference median')
    q=base[(base.protocol=='TH2')&base.model.str.contains('36x12')].sort_values('gradient');ax.plot(q.gradient*100,q.threshold_s/3600,'o-',label='Original 0 K reference');z=pd.DataFrame(threshold);q=z[(z.protocol=='TH2')].sort_values('gradient');ax.plot(q.gradient*100,q.threshold_h,'s-',label='0 °C reference sensitivity');ax.set(xlabel='Hydraulic head gradient (%)',ylabel='Thaw threshold time (h)');ax.legend(frameon=False,fontsize=8);fig.tight_layout();p=out/'figures'/'TH2_threshold_datum';fig.savefig(str(p)+'.png',dpi=180);fig.savefig(str(p)+'.svg');plt.close(fig)
    print('datum comparisons',len(rows),'thresholds',len(threshold))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);a=p.parse_args();main(a.out)
