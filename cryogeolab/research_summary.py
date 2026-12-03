"""Post-hoc stratification of the archived RC3 paired held-out depth-pair scores.
No refitting, no new model claims. Equal weight per site within each stratum.
"""
import argparse
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--scores',type=Path,default=Path(__file__).resolve().parents[1]/'results/rc3/field_scores.csv')
    p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    s=pd.read_csv(a.scores)
    keys=['dataset','site','shallow_m','deep_m','test_year']
    assert not s.duplicated(keys+['model']).any()
    w=s.pivot(index=keys,columns='model',values='rmse_C').reset_index()
    assert w[['lag_transfer','harmonic_transfer','climatology','shallow_offset']].notna().all().all()
    w['gap_m']=w.deep_m-w.shallow_m
    assert (w.gap_m>0).all()
    w['gap_group']=pd.cut(w.gap_m,[-np.inf,.2500000001,1.0000000001,np.inf],labels=['<=0.25 m','0.25–1 m','>1 m'])
    w['delta_C']=w.lag_transfer-w.harmonic_transfer
    rows=[]
    for (ds,grp),g in w.groupby(['dataset','gap_group'],observed=True,sort=True):
        sites=g.groupby('site')[['lag_transfer','harmonic_transfer','delta_C']].mean()
        rows.append(dict(dataset=ds,gap_group=str(grp),pairs=len(g),sites=len(sites),lag_rmse_C=sites.lag_transfer.mean(),harmonic_rmse_C=sites.harmonic_transfer.mean(),delta_C=sites.delta_C.mean(),sites_lag_better=int((sites.delta_C<0).sum())))
    r=pd.DataFrame(rows);r.to_csv(a.out/'depth_gap_scores.csv',index=False)
    w.to_csv(a.out/'depth_pair_comparison.csv',index=False)
    q=r[r.dataset.isin(['D009','D010'])].copy(); q['label']=q.dataset.map({'D009':'Alaska','D010':'Canada'})+' | '+q.gap_group
    fig,ax=plt.subplots(figsize=(7.4,4.4),layout='constrained');y=np.arange(len(q));ax.barh(y-.18,q.harmonic_rmse_C,height=.34,label='Harmonic');ax.barh(y+.18,q.lag_rmse_C,height=.34,label='Lag');ax.set_yticks(y,q.label);ax.invert_yaxis();ax.set_xlabel('Site-weighted mean RMSE (°C)');ax.legend();ax.grid(axis='x',alpha=.2);ax.set_axisbelow(True)
    for ext in ['png','svg']:fig.savefig(a.out/f'Fig_depth_gap.{ext}',dpi=300)
    plt.close(fig)
    print(r.to_string(index=False))
if __name__=='__main__':main()
