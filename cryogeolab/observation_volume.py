"""Conditional volume-budget consistency of sparse experimental observations.
Not a measurement-error finding. No inferred ice content or air fraction.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from .coupled_ice1d import RHO,RHO_I

def volume_lower_bound(heave,uptake):
    """Minimum initial void-gas thickness if initial ice=0, final ice>=0,
    fixed area, incompressible solids and phases, and net uptake enters sample."""
    return np.maximum(np.asarray(uptake)-np.asarray(heave),0.)

def run(obs,out):
    obs=Path(obs);out=Path(out);a=pd.read_csv(obs/'uptake_pairs.csv');a['heave_minus_uptake_mm']=a.heave_mm-a.uptake_mm;a['minimum_initial_air_mm']=volume_lower_bound(a.heave_mm,a.uptake_mm)
    a['minimum_initial_air_bulk_pct']=a.minimum_initial_air_mm # 100-mm nominal initial height
    a['minimum_initial_air_pore_pct']=100*a.minimum_initial_air_mm/(100*a.test.map({2:.37,4:.32}))
    a['strict_saturated_limit_inconsistent']=a.heave_minus_uptake_mm<0
    a.to_csv(out/'observation_volume_bounds.csv',index=False)
    return a
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--observations',required=True);p.add_argument('--out',required=True);a=p.parse_args();run(a.observations,a.out)
