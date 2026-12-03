import unittest
import numpy as np
import pandas as pd
from cryogeolab.mri_analysis import crossing,thermal_cross,tidy_time,interp,heat_model,PROFILE_TIMES,TEMP_COLS,WATER_COLS,Z
class MRITests(unittest.TestCase):
    def test_crossing(self): self.assertAlmostEqual(crossing([0,50,100],[30,25,5],20),62.5)
    def test_no_crossing(self): self.assertEqual(crossing([0,100],[30,25],20),100);self.assertEqual(crossing([0,100],[10,5],20),0)
    def test_temperature_crossing(self): self.assertEqual(thermal_cross([0,100],[1,-3]),25)
    def test_duplicate_time(self): self.assertEqual(tidy_time(pd.DataFrame([[1,2],[0,1],[1,4]])).values.tolist(),[[0,1],[1,3]])
    def test_no_extrapolation(self): self.assertTrue(np.isnan(interp([0,1],[2,3],[-1,2])).all())
    def test_uniform_heat(self): np.testing.assert_allclose(heat_model([0,5,10],[2]*3,[2]*3,[2]*6,1e-7),2,atol=1e-12)
    def test_linear_steady_heat(self): np.testing.assert_allclose(heat_model([0,5,10],[-3]*3,[2]*3,np.linspace(2,-3,6),1e-7),np.tile(np.linspace(2,-3,6),(3,1)),atol=1e-12)
    def test_profile_metadata(self): self.assertTrue(all(len(v)==7 and v[0]==0 for v in PROFILE_TIMES.values()))
    def test_sensor_mapping(self): self.assertEqual(set(TEMP_COLS),set(Z));self.assertEqual(set(WATER_COLS.values()),set(range(1,7)))
