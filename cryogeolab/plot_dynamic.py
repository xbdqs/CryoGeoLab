import argparse
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def main(out):
    out=Path(out);figs=out/'figures';figs.mkdir(exist_ok=True)
    plt.rcParams.update({'font.size':10,'svg.fonttype':'none','axes.spines.top':True,'axes.spines.right':True})
    def save(fig,name):
        for ext in ['png','svg']:fig.savefig(figs/(name+'.'+ext),dpi=300,bbox_inches='tight')
        plt.close(fig)
    p=pd.read_csv(out/'dynamic_profiles.csv');p=p[(p.cells==80)&(p.time_s==1800)]
    for col,label in [('T_C','Temperature (°C)'),('w','Total water equivalent (m³/m³)'),('ice_equiv','Ice water equivalent (m³/m³)'),('k_W_mK','Thermal conductivity (W m⁻¹ K⁻¹)'),('C_J_m3K','Sensible heat capacity (J m⁻³ K⁻¹)')]:
        fig,ax=plt.subplots(figsize=(5.6,4.1));
        for mode,g in p.groupby('mode'):ax.plot(g[col],g.z_m,label=mode)
        ax.invert_yaxis();ax.set(xlabel=label,ylabel='Depth (m)');ax.legend(fontsize=8);save(fig,'Fig_profile_'+col)
    d=pd.read_csv(out/'d007_shape_comparison.csv');d=d[d.assumed_water==.25]
    for prop,g in d.groupby('property'):
        fig,ax=plt.subplots(figsize=(5.6,3.7));o=g[g.mixing=='geometric'].sort_values('T_C');ax.plot(o.T_C,o.observed_ratio,'ko-',label='D007 means')
        for mode,a in g.groupby('mixing'):a=a.sort_values('T_C');ax.plot(a.T_C,a.predicted_ratio,'o--',label=mode)
        ax.set(xlabel='Temperature (°C)',ylabel='Ratio to +20 °C');ax.legend();save(fig,'Fig_D007_'+prop.replace(' ','_'))
    a=pd.read_csv(out/'warm_analytic.csv');fig,ax=plt.subplots(figsize=(5.6,3.7));ax.loglog(a.cells,a.temperature_rmse,'o-');ax.set(xlabel='Number of cells',ylabel='Temperature RMSE (°C)');save(fig,'Fig_warm_analytic')
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--out',required=True);main(a.parse_args().out)
