import unittest
import numpy as np
from cryogeolab.interfrost_reference import clean, interp, crossing, GR, PAT
class TestReference(unittest.TestCase):
    def test_header_patterns(self):
        self.assertEqual(PAT.fullmatch('TH3_MP4_Pt1_GrH3').groups(),('TH3','4_Pt1','3'))
        self.assertEqual(GR['TH3'],[.03,.06,.09,.15])
    def test_duplicates_and_order(self):
        a=np.array([[1.,3.],[0.,1.],[1.,5.],[2.,7.]])
        b,q=clean(a,'Tmin_C');np.testing.assert_array_equal(b,[[0,1],[1,4],[2,7]])
        self.assertEqual(q['time_reversals'],1);self.assertEqual(q['duplicate_time'],1)
    def test_invalid_keq(self):
        a=np.array([[0.,0.],[1.,2.],[2.,-1.],[3.,1.]])
        b,q=clean(a,'keq_m_s');np.testing.assert_array_equal(b,[[1,2],[3,1]]);self.assertEqual(q['invalid_value'],2)
    def test_no_extrapolation(self):
        r=interp(np.array([[1.,0.],[3.,2.]]),np.array([0.,1.,2.,3.,4.]));np.testing.assert_allclose(r,[np.nan,0,1,2,np.nan],equal_nan=True)
    def test_threshold(self):
        a=np.array([[0.,-2.],[3.,1.]])
        self.assertAlmostEqual(crossing(a,0,'up'),2)
        self.assertTrue(np.isnan(crossing(a,0,'down')))
        self.assertAlmostEqual(crossing(np.array([[0.,2.],[3.,-1.]]),0,'down'),2)
