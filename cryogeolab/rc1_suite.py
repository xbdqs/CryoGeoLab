"""Parallel configured examples and independent output audit."""
import argparse,json,hashlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np,pandas as pd
from .project import run
from .fracture_bridge import StableBondNetwork

def execute(arg):
    p,out=arg;return run(json.loads(Path(p).read_text()),Path(out)/Path(p).stem)
def suite(out,workers):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    cases=sorted(Path(__file__).resolve().parent.parent.joinpath('examples').glob('*.json'))
    args=[(p,out) for p in cases];
    if workers==1:res=list(map(execute,args))
    else:
        with ProcessPoolExecutor(max_workers=min(workers,len(args))) as pool:res=list(pool.map(execute,args))
    pd.DataFrame(res).to_csv(out/'cases.csv',index=False)
    audit=[]
    for p in cases:
        d=out/p.stem;c=json.loads((d/'project.json').read_text());f=pd.read_csv(d/'fields.csv');m=pd.read_csv(d/'metrics.csv');l=pd.read_csv(d/'ledger.csv');g=c['grid'];V=g['height']/g['nz']*(g['width']/g['nx'] if 'nx' in g else 1.);zero=f[f.time_s==0];H0=zero.enthalpy_J_m3.sum()*V;W0=zero.water.sum()*V if 'water' in f else 0.
        for t,v in f.groupby('time_s'):
            hist=l[l.time_s<=t+1e-8];a=v.enthalpy_J_m3.sum()*V-H0-hist.boundary_heat.sum();b=(v.water.sum()*V-W0-hist.boundary_water.sum()) if 'water' in v else 0.;r=m[m.time_s==t].iloc[0];audit.append(dict(case=p.stem,time_s=t,heat_residual=a,water_residual=b,heat_ledger_error=a-r.heat_residual_J,water_ledger_error=b-r.water_residual_m))
    a=pd.DataFrame(audit);a.to_csv(out/'audit.csv',index=False)
    assert a.heat_residual.abs().max()<.02 and a.water_residual.abs().max()<1e-9
    units={r['name']:r['budget_units'] for r in res};a['budget_units']=a.case.map(units);a.to_csv(out/'audit.csv',index=False)
    budgets=[dict(budget_units=k,max_heat_residual=float(v.heat_residual.abs().max()),max_water_residual=float(v.water_residual.abs().max())) for k,v in a.groupby('budget_units')]
    # Compare matched configurations and original 1D reduction on coincident cell centers.
    comparisons=[]
    for a1,b1 in [('column_heat','section_heat'),('column_pressure','section_pressure')]:
        f=pd.read_csv(out/a1/'fields.csv');s=pd.read_csv(out/b1/'fields.csv');cols=['T_C']+(['head_m'] if 'head_m' in f else []);s=s.groupby(['time_s','z_m'],as_index=False)[cols].mean();v=f.merge(s,on=['time_s','z_m'],suffixes=('_1','_2'),validate='one_to_one');assert len(v)==len(f)
        for k in cols:comparisons.append(dict(pair=a1+' / '+b1,quantity=k,max_abs=float(abs(v[k+'_1']-v[k+'_2']).max())))
    pd.DataFrame(comparisons).to_csv(out/'reductions.csv',index=False)
    # Repeat symmetric fracture with near-tie policy; explicitly flag mechanisms.
    paths=[];pts=np.column_stack([a.ravel() for a in np.meshgrid(np.linspace(0,1,11),np.linspace(0,1,11))]);left=np.flatnonzero(pts[:,0]==0);right=np.flatnonzero(pts[:,0]==1)
    for rep in range(2):
        net=StableBondNetwork(pts,.21,E=1e7,critical=.002);reason='';last=0.
        for e in np.linspace(0,.003,31):
            fixed={**{int(2*i):0. for i in left},**{int(2*i):e for i in right},int(2*left[0]+1):0.}
            try:r=net.advance(fixed)
            except RuntimeError as exc:reason=str(exc);break
            last=e
        paths.append(dict(repeat=rep,last_accepted_strain=last,broken=int((~net.active).sum()),status='stopped' if reason else 'complete',reason=reason,active_sha256=hashlib.sha256(net.active.tobytes()).hexdigest()))
    pd.DataFrame(paths).to_csv(out/'symmetric_replay.csv',index=False)
    assert paths[0]['active_sha256']==paths[1]['active_sha256'] and paths[0]['last_accepted_strain']==paths[1]['last_accepted_strain']
    feedback=pd.read_csv(out/'roadbed_crack_feedback'/'metrics.csv');passive=pd.read_csv(out/'roadbed_crack_passive'/'metrics.csv');none=pd.read_csv(out/'roadbed_no_crack'/'metrics.csv');led=pd.read_csv(out/'roadbed_crack_feedback'/'ledger.csv')
    assert np.all(np.diff(feedback.broken_bonds)>=0) and feedback.broken_bonds.iloc[-1]>0
    assert abs(feedback.water_change_m.iloc[-1]-passive.water_change_m.iloc[-1])>1e-9
    assert np.allclose(passive[none.columns],none,rtol=1e-11,atol=1e-10)
    assert led.crack_energy_identity.abs().max()<1e-8 and led.crack_force_residual.abs().max()<1e-6
    assert np.allclose(led.crack_used_max.iloc[1:],led.crack_next_max.iloc[:-1],rtol=0,atol=1e-13)
    bridge=dict(broken_final=int(feedback.broken_bonds.iloc[-1]),passive_broken_final=int(passive.broken_bonds.iloc[-1]),water_feedback_L_m=float(feedback.water_change_m.iloc[-1]*1000),water_passive_L_m=float(passive.water_change_m.iloc[-1]*1000),max_crack_energy_identity=float(led.crack_energy_identity.abs().max()),max_crack_force_residual=float(led.crack_force_residual.abs().max()),lagged_history_passed=True)
    (out/'bridge_summary.json').write_text(json.dumps(bridge,indent=2))
    import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
    dest=out/'figures';dest.mkdir(exist_ok=True)
    def save(fig,name):
        for ext in ('png','svg'):fig.savefig(dest/(name+'.'+ext),dpi=180,bbox_inches='tight')
        plt.close(fig)
    for col,label in [('Tmin_C','Minimum temperature (°C)'),('water_change_m','Net water uptake (m²)'),('mean_heave_mm','Mean surface displacement (mm)'),('max_crack_damage','Maximum mapped crack damage')]:
        fig,ax=plt.subplots(figsize=(6.5,4.2))
        for p in cases:
            if not p.stem.startswith('roadbed'):continue
            m=pd.read_csv(out/p.stem/'metrics.csv')
            if col in m:ax.plot(m.time_s/60,m[col],'-o',label=p.stem)
        ax.set(xlabel='Time (min)',ylabel=label);ax.legend(fontsize=8);save(fig,col)
    f=pd.read_csv(out/'roadbed_crack_feedback'/'fields.csv');b=pd.read_csv(out/'roadbed_crack_feedback'/'bonds.csv');v=f[f.time_s==f.time_s.max()];edges=b[b.time_s==b.time_s.max()];fig,ax=plt.subplots(figsize=(6,4));im=ax.imshow(v.pivot(index='z_m',columns='x_m',values='crack_damage'),origin='lower',extent=[0,.3,0,.2],aspect='equal');fig.colorbar(im,ax=ax,label='Mapped bond damage');
    for _,r in edges[~edges.active].iterrows():ax.plot([r.x1,r.x2],[r.z1,r.z2],color='black',lw=.7)
    ax.set(xlabel='x (m)',ylabel='z (m)');save(fig,'crack_field')
    summary=dict(cases=len(res),accepted=sum(r['accepted'] for r in res),rejected=sum(r['rejected'] for r in res),budgets=budgets,bridge=bridge,symmetric_replay=paths);(out/'summary.json').write_text(json.dumps(summary,indent=2));print(summary)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--workers',type=int,default=4);a=p.parse_args();suite(a.out,a.workers)
