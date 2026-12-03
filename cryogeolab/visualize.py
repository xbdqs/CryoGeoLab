"""Geometry preview and output snapshots; no solver dependencies beyond project."""
import argparse,json
from pathlib import Path
import numpy as np,pandas as pd

def geometry_figure(config):
    from matplotlib.figure import Figure
    from matplotlib.colors import ListedColormap, BoundaryNorm
    from matplotlib.patches import Patch
    from .project import prepare
    g,_,labels,*_=prepare(config);names=sorted(set(labels.ravel()));idx=np.zeros(labels.shape,int)
    for i,n in enumerate(names):idx[labels==n]=i
    from matplotlib import colormaps
    colors=colormaps['tab20'](np.linspace(0,1,len(names)));cmap=ListedColormap(colors)
    fig=Figure(figsize=(7,4),layout='constrained');ax=fig.add_subplot();ax.imshow(idx,origin='lower',extent=(0,g.width,0,g.height),cmap=cmap,norm=BoundaryNorm(np.arange(len(names)+1)-.5,len(names)),aspect='equal');ax.legend(handles=[Patch(color=colors[i],label=n) for i,n in enumerate(names)],loc='upper left',bbox_to_anchor=(1,1));ax.set(xlabel='x (m)',ylabel='z (m)',title='Cell-centred material assignment')
    for zone in config.get('zones',[]):
        if 'polygon' in zone:
            p=np.array(zone['polygon']);p=np.vstack([p,p[0]]);ax.plot(p[:,0],p[:,1],'k--',lw=.8)
    return fig

def field_figure(fields,quantity,time_s=None):
    from matplotlib.figure import Figure
    f=pd.read_csv(fields) if isinstance(fields,(str,Path)) else fields
    if quantity not in f.select_dtypes('number').columns or quantity in ('time_s','x_m','z_m'):raise ValueError('invalid spatial field')
    t=float(f.time_s.max() if time_s is None else time_s);v=f[np.isclose(f.time_s,t,rtol=0,atol=1e-7)]
    if v.empty:raise ValueError('snapshot time not found')
    a=v.pivot(index='z_m',columns='x_m',values=quantity);fig=Figure(figsize=(7,4),layout='constrained');ax=fig.add_subplot()
    if a.isna().any().any():raise ValueError('incomplete rectangular snapshot')
    if len(a.columns)==1:ax.plot(a.iloc[:,0],a.index);ax.set(xlabel=quantity,ylabel='z (m)')
    else:
        x=a.columns.to_numpy();z=a.index.to_numpy();dx=(x[1]-x[0])/2;dz=(z[1]-z[0])/2;im=ax.imshow(a,origin='lower',extent=(x[0]-dx,x[-1]+dx,z[0]-dz,z[-1]+dz),aspect='equal');fig.colorbar(im,ax=ax,label=quantity);ax.set(xlabel='x (m)',ylabel='z (m)')
    ax.set_title(f't = {t/60:g} min');return fig

def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='mode',required=True);g=sub.add_parser('geometry');g.add_argument('project');f=sub.add_parser('field');f.add_argument('fields');f.add_argument('quantity');f.add_argument('--time-s',type=float)
    for a in (g,f):a.add_argument('--out',required=True)
    a=p.parse_args();fig=geometry_figure(json.loads(Path(a.project).read_text(encoding='utf-8'))) if a.mode=='geometry' else field_figure(a.fields,a.quantity,a.time_s);fig.savefig(a.out,dpi=180)
if __name__=='__main__':main()
