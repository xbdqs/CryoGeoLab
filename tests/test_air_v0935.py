import unittest
import numpy as np
from cryogeolab.retained_air1d import RetainedAirSoil, UnifiedSoil
from cryogeolab.coupled_ice1d import CoupledIceColumn,IceOptions,Boundary
class TestAir(unittest.TestCase):
    def test_reduction(self):
        a=UnifiedSoil().state([-2e4,0,1e4],[-1,.1,-.2]);b=RetainedAirSoil().state([-2e4,0,1e4],[-1,.1,-.2]);
        for k in a:np.testing.assert_allclose(a[k],b[k],atol=1e-12,rtol=1e-13)
    def test_ceiling(self):
        s=RetainedAirSoil(ceiling=.97);np.testing.assert_allclose(s.saturation([0,1000]),.97);self.assertLess(s.saturation(-1e5),.97)
    def test_spatial_ceiling(self):
        s=RetainedAirSoil(ceiling=(.95,.98));a=s.state([0,0],[2,2]);np.testing.assert_allclose(a['va'],s.n0*np.array([.05,.02]));np.testing.assert_allclose(a['vl']+a['va'],s.n0)
    def test_invalid(self):
        for kw in [{'ceiling':1.01},{'ceiling':0},{'ice_weight':-1}]:
            with self.assertRaises(ValueError):RetainedAirSoil(**kw)
    def test_weight_warm(self):
        a=RetainedAirSoil(ice_weight=0).state([1000,0],[1,2]);b=RetainedAirSoil().state([1000,0],[1,2]);np.testing.assert_allclose(a['e'],b['e'])
    def test_weight_frozen(self):
        a=RetainedAirSoil(ice_weight=0).state([0],[-1]);b=RetainedAirSoil().state([0],[-1]);self.assertEqual(a['e'][0],0);self.assertGreater(b['e'][0],0)
    def test_coupled_closure(self):
        s=RetainedAirSoil(ceiling=.97,ice_weight=.5);c=CoupledIceColumn(.1,2,s);a=c.state([0,-1000],[-.5,-1],[1,2]);np.testing.assert_allclose(a['vl']+a['vi']+a['va']+a['lens_volume']+1-s.n0,a['J']);np.testing.assert_allclose(a['L']+a['matrix_I']+a['lens'],a['m'])
    def test_transient_budget(self):
        c=CoupledIceColumn(.1,8,RetainedAirSoil(ceiling=.97,ice_weight=.5),IceOptions(.2,2e-10));r,_=c.integrate(0,.2,600,30,lambda t:(Boundary(-3),Boundary(.2,0)),[300]);self.assertLess(abs(r[-1]['mass_residual_kg_m2']),1e-7);self.assertLess(abs(r[-1]['heat_residual_J_m2']),.1)
