"""Postprocess saved tables independently of the solver. Raise on failed checks."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd


def audit(out):
    out=Path(out); p=pd.read_csv(out/'profiles.csv'); l=pd.read_csv(out/'ledger.csv'); c=pd.read_csv(out/'config.csv').set_index('case'); s=pd.read_csv(out/'scores.csv').set_index('case'); cv=pd.read_csv(out/'convergence.csv')
    assert set(p.case)==set(l.case)==set(c.index)==set(s.index)
    assert not p.duplicated(['case','time_s','ix','iz']).any()
    assert not l.duplicated(['case','step']).any()
    metrics=[]; patch=[]; patchmaps={}
    for name,rows in p.groupby('case',sort=False):
        cfg=c.loc[name]; dx=cfg.width_m/cfg.nx;dz=cfg.height_m/cfg.nz;vol=dx*dz
        T=rows.temperature_C.to_numpy(); f=np.clip((T-rows.solidus_C)/(rows.liquidus_C-rows.solidus_C),0.,1.); f=f*f*(3-2*f)
        H=rows.capacity_J_m3K*T+rows.latent_J_m3*f
        errH=float(np.max(np.abs(H-rows.enthalpy_J_m3)));errF=float(np.max(np.abs(f-rows.liquid_fraction)))
        assert errH<1e-6 and errF<1e-12
        assert rows.groupby('time_s').size().eq(cfg.nx*cfg.nz).all()
        ll=l[l.case==name].sort_values('step'); assert len(ll)==int(s.loc[name,'steps']);assert np.allclose(ll.time_s,ll.step*cfg.dt_s)
        inputs=ll[['heat_left','heat_right','heat_bottom','heat_top','source_heat']].sum(axis=1).to_numpy()
        cumulative=np.cumsum(inputs); E0=float(rows.loc[rows.time_s==0,'enthalpy_J_m3'].sum()*vol)
        energy=ll.energy_J_m.to_numpy(); delta=np.diff(np.r_[E0,energy]);err_step=float(np.max(np.abs(delta-inputs)))
        err_global=float(np.max(np.abs(energy-E0-cumulative)))
        err_snap=0.
        for time,rr in rows.groupby('time_s'):
            energy_snap=float(rr.enthalpy_J_m3.sum()*vol)
            expected=E0 if time==0 else float(ll.loc[ll.time_s==time,'energy_J_m'].iloc[0]); err_snap=max(err_snap,abs(energy_snap-expected))
            if cfg.group=='patch':
                a=rr.sort_values(['iz','ix']);shape=(int(cfg.nz),int(cfg.nx));tm=a.temperature_C.to_numpy().reshape(shape);kx=a.kx_W_mK.to_numpy().reshape(shape)
                fl=2/(1/kx[:,:-1]+1/kx[:,1:])*(tm[:,:-1]-tm[:,1:])/dx
                ice_eq=float(((1-a.liquid_fraction)*a.latent_J_m3).sum()*vol/333700.)
                patch.append(dict(case=name,time_s=time,mean_temperature_C=tm.mean(),min_C=tm.min(),max_C=tm.max(),cold_area_m2=float((tm<0).sum()*vol),ice_equivalent_kg_m=ice_eq,max_lateral_heat_flux_W_m2=float(np.abs(fl).max()),reflection_error_C=float(np.abs(tm-tm[:,::-1]).max())))
                patchmaps[name,time]=tm
        assert err_step<.01 and err_global<.02 and err_snap<1e-6
        assert np.max(np.abs(cumulative-ll.cumulative_input_J_m))<1e-6
        final=rows[rows.time_s==cfg.end_s]
        rmse=float(np.sqrt(np.mean((final.temperature_C-final.exact_C)**2))) if final.exact_C.notna().all() else None
        if rmse is not None: assert abs(rmse-s.loc[name,'rmse_C'])<1e-12
        metrics.append(dict(case=name,enthalpy_reconstruction_J_m3=errH,phase_fraction_reconstruction=errF,max_step_budget_J_m=err_step,max_cumulative_budget_J_m=err_global,max_snapshot_energy_difference_J_m=err_snap,reference_rmse_C=rmse))
    assert cv[cv.group=='space_time'].observed_order.min()>1.9
    assert cv[cv.group=='phase_mms'].observed_order.min()>1.9
    assert cv[cv.group=='time'].observed_order.min()>.9
    assert s.loc['reduction_1d','max_error_C']<1e-8 and s.loc['uniform_phase_source','max_error_C']<1e-8
    pd.DataFrame(metrics).to_csv(out/'audit.csv',index=False);pd.DataFrame(patch).to_csv(out/'patch_metrics.csv',index=False)
    diffs=[]
    for time in [0.,21600.,32400.,43200.]:
        coarse=patchmaps['patch_24',time];fine=patchmaps['patch_48',time];a=fine.reshape(coarse.shape[0],2,coarse.shape[1],2).mean(axis=(1,3));d=a-coarse
        diffs.append(dict(time_s=time,rmse_C=float(np.sqrt(np.mean(d*d))),max_difference_C=float(np.abs(d).max())))
    pd.DataFrame(diffs).to_csv(out/'patch_refinement.csv',index=False)
    m=pd.DataFrame(metrics)
    summary=dict(status='pass',cases=len(s),steps=len(l),profile_rows=len(p),max_step_budget_J_m=float(m.max_step_budget_J_m.max()),max_cumulative_budget_J_m=float(m.max_cumulative_budget_J_m.max()),max_enthalpy_reconstruction_J_m3=float(m.enthalpy_reconstruction_J_m3.max()),max_snapshot_energy_difference_J_m=float(m.max_snapshot_energy_difference_J_m.max()),max_newton_iterations=int(s.max_newton_iterations.max()),max_cell_residual_J_m3=float(s.max_cell_residual_J_m3.max()),scope='offline enthalpy and ledger reconstruction; does not recompute all local fluxes at every time step')
    (out/'summary_v094.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary,indent=2))

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--out',required=True);audit(a.parse_args().out)
