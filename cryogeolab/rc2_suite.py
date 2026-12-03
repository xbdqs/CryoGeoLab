"""RC2 configured engineering and parameter sweep verification."""
import argparse,json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np,pandas as pd
from .project import run,prepare
from .sweep import sweep
from .visualize import geometry_figure,field_figure
from .geometry import polygon_mask

def execute(args):
    c,out=args;return run(c,Path(out)/c['name'])
def suite(out,workers=4):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);ex=Path(__file__).resolve().parent.parent/'examples_rc2'
    def load(n):return json.loads((ex/(n+'.json')).read_text())
    cases=[load('inclined_layer_'+k) for k in ('scalar','directional','passive','no_crack')]
    args=[(c,str(out)) for c in cases]
    if workers==1:results=list(map(execute,args))
    else:
        with ProcessPoolExecutor(max_workers=min(workers,len(args))) as pool:results=list(pool.map(execute,args))
    pd.DataFrame(results).to_csv(out/'cases.csv',index=False)
    sw=sweep(load('inclined_layer_sweep'),load('sweep_axes'),out/'sweep',workers)
    assert all(r['status']=='complete' for r in sw)
    audit=[];rows=[]
    for c in cases:
        d=out/c['name'];f=pd.read_csv(d/'fields.csv');m=pd.read_csv(d/'metrics.csv');l=pd.read_csv(d/'ledger.csv');g=c['grid'];V=g['height']/g['nz']*g['width']/g['nx'];zero=f[f.time_s==0];H0=zero.enthalpy_J_m3.sum()*V;W0=zero.water.sum()*V
        for t,v in f.groupby('time_s'):
            hist=l[l.time_s<=t+1e-8];a=v.enthalpy_J_m3.sum()*V-H0-hist.boundary_heat.sum();b=v.water.sum()*V-W0-hist.boundary_water.sum();audit.append(dict(case=c['name'],time_s=t,heat_residual_J_m=a,water_residual_m2=b))
        r=m.iloc[-1];rows.append(dict(case=c['name'],water_L_m=r.water_change_m*1000,mean_heave_mm=r.mean_heave_mm,broken_bonds=int(r.get('broken_bonds',0)),max_damage=r.max_damage,max_crack_damage=r.get('max_crack_damage',0),factor_x=float(f.crack_factor_x.max()) if 'crack_factor_x' in f else 1.,factor_z=float(f.crack_factor_z.max()) if 'crack_factor_z' in f else 1.))
        if 'crack_x' in f:assert np.max(abs(f.crack_x+f.crack_z-f.crack_damage))<1e-12
    a=pd.DataFrame(audit);a.to_csv(out/'audit.csv',index=False);assert a.heat_residual_J_m.abs().max()<.02 and a.water_residual_m2.abs().max()<1e-9
    comp=pd.DataFrame(rows);comp.to_csv(out/'comparison.csv',index=False)
    p=pd.read_csv(out/'inclined_layer_passive'/'metrics.csv');n=pd.read_csv(out/'inclined_layer_no_crack'/'metrics.csv');assert np.allclose(p[n.columns],n,rtol=1e-10,atol=1e-10)
    geometry=[]
    for nx,nz in [(12,8),(24,16),(48,32),(96,64)]:
        from .heat2d import Grid2D
        g=Grid2D(.3,.2,nx,nz);mask,exact=polygon_mask(*g.mesh,cases[0]['zones'][0]['polygon'],g.width,g.height);area=mask.sum()*g.volume;geometry.append(dict(nx=nx,nz=nz,exact_area_m2=exact,assigned_area_m2=area,relative_error=(area-exact)/exact))
    pd.DataFrame(geometry).to_csv(out/'geometry.csv',index=False)
    figdir=out/'figures';figdir.mkdir();
    def save(fig,name):
        for ext in ('png','svg'):fig.savefig(figdir/(name+'.'+ext),dpi=180)
    save(geometry_figure(cases[0]),'geometry')
    for q in ('T_C','crack_damage','crack_factor_x','crack_factor_z','sigma_z_Pa'):save(field_figure(out/'inclined_layer_directional'/'fields.csv',q,3600),'freeze_'+q)
    from matplotlib.figure import Figure
    fig=Figure(figsize=(7,4),layout='constrained');ax=fig.add_subplot()
    for c in cases:
        m=pd.read_csv(out/c['name']/'metrics.csv');ax.plot(m.time_s/60,m.water_change_m*1000,'-o',label=c['name'].replace('inclined_layer_',''))
    ax.set(xlabel='Time (min)',ylabel='Net water uptake (L/m)');ax.legend();save(fig,'water')
    df=pd.DataFrame(sw);fig=Figure(figsize=(7,4),layout='constrained');ax=fig.add_subplot();p1='["soil","ks"]';p2='["materials","weak","mx"]'
    for v,d in df.groupby(p2):ax.plot(d[p1],d.final_water_change_m*1000,'-o',label=f'weak mx={v:g}')
    ax.set(xlabel='Saturated hydraulic conductivity (m/s)',ylabel='Net water uptake (L/m)');ax.legend();save(fig,'sweep_water')
    summary=dict(engineering_cases=len(results),sweep_cases=len(sw),accepted=sum(r['accepted'] for r in results)+sum(r['accepted'] for r in sw),rejected=sum(r['rejected'] for r in results)+sum(r['rejected'] for r in sw),max_heat_residual_J_m=float(a.heat_residual_J_m.abs().max()),max_water_residual_m2=float(a.water_residual_m2.abs().max()),passive_matches_no_crack=True,comparison=rows,geometry=geometry)
    (out/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--workers',type=int,default=4);a=p.parse_args();suite(a.out,a.workers)
