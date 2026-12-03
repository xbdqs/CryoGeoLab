import unittest,tempfile
from pathlib import Path
from unittest.mock import patch
import pandas as pd
from cryogeolab.replay_v084 import run,TRACE_COLUMNS,PROFILE_COLUMNS
from cryogeolab.finalize_v084 import compare
from cryogeolab.replay_repair import audit_case
class ReplayRepairTests(unittest.TestCase):
    def test_empty_fixed_trace(self):
        with patch('cryogeolab.pressure1d.PressureColumn.step',side_effect=RuntimeError('forced failure')):
            s,t,p,_=run('fixed',[225.])
        self.assertEqual(s['status'],'failed');self.assertEqual(s['steps'],0);self.assertEqual(list(t),TRACE_COLUMNS);self.assertEqual(list(p),PROFILE_COLUMNS)
    def test_empty_comparison(self):
        with tempfile.TemporaryDirectory() as tmp:
            a=Path(tmp)/'a.csv';b=Path(tmp)/'b.csv';pd.DataFrame(columns=PROFILE_COLUMNS).to_csv(a,index=False);b.write_text('\n');self.assertEqual(compare(a,b,'test'),[])
    def test_failed_budget_not_zero(self):
        with tempfile.TemporaryDirectory() as tmp, patch('cryogeolab.pressure1d.PressureColumn.step',side_effect=RuntimeError('forced failure')):
            s=audit_case(([225.],Path(tmp),1e-9,0.))
            self.assertIsNone(s['water_residual_m_cumulative_abs']);self.assertIsNone(s['relative_energy_budget'])
            self.assertEqual(s['status'],'failed')
