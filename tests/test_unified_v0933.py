import unittest
from dataclasses import replace
import numpy as np
from cryogeolab.unified1d import UnifiedSoil,UnifiedColumn,Boundary,RHO,RHO_I,LF,T0
from cryogeolab.saturated1d import SaturatedSoil
class TestUnified(unittest.TestCase):
    def test_saturated_reduction(self):
        p=np.array([0.,10000.,100000.]);t=np.array([2.,-.2,-.5]);a=SaturatedSoil().state(p,t);b=UnifiedSoil(pressure_shift=0).state(p,t)
        for k in a:
            if k!='valid':np.testing.assert_allclose(a[k],b[k],rtol=1e-14,atol=1e-12)
        np.testing.assert_equal(b['va'],0.)
    def test_retention_continuity(self):
        s=UnifiedSoil();p=-np.array([0,4999.,5000.,5000.001,10000,50000,500000]);v=s.saturation(p);self.assertTrue(np.all(np.diff(v)<=0));self.assertEqual(v[2],1);self.assertLess(abs(v[3]-v[2]),1e-12);self.assertGreaterEqual(v[-1],s.residual_saturation)
    def test_phase_volume_and_mass(self):
        s=UnifiedSoil();a=s.state([-50000,0,1e4,-150000],[2,-1,-.2,-.1]);np.testing.assert_allclose(a['vl']+a['vi']+a['va'],a['J']-(1-s.n0),atol=1e-14);np.testing.assert_allclose(a['L']+a['I'],a['m']);self.assertTrue(np.all(a['va']>=0));self.assertTrue(a['tensile'][-1])
    def test_pressure_shift(self):
        s=UnifiedSoil();p=-100000.;self.assertLess(s.state(p,-.2)['x'],replace(s,pressure_shift=0.).state(p,-.2)['x']);self.assertEqual(s.state(-300000,-.2)['x'],0.)
    def test_gcc_and_stress(self):
        s=UnifiedSoil(load=10000);a=s.state(-25000,-.4);self.assertAlmostEqual(a['pi']/RHO_I-a['p']/RHO+LF*a['t']/T0,0,places=10);self.assertAlmostEqual(s.modulus*a['e']+s.load,s.biot*a['mix'])
    def test_tension_limit(self):
        with self.assertRaises(ValueError): UnifiedSoil(tension_limit=100000).state(-150000,2)
    def test_no_flux_unsaturated_equilibrium(self):
        c=UnifiedColumn(.04,4);r,p=c.integrate(-30000,2,120,30,lambda t:(Boundary(2),Boundary(2)));self.assertLess(abs(r[-1]['heave_mm']),1e-9);self.assertLess(abs(r[-1]['mass_residual_kg_m2']),1e-9);self.assertLess(abs(r[-1]['net_water_kg_m2']),1e-10)
    def test_strong_cooling(self):
        c=UnifiedColumn(.1,10);r,p=c.integrate(0,.2,3600,60,lambda t:(Boundary(-3),Boundary(.2,0)));self.assertLess(min(a['S'] for a in p),1);self.assertLess(abs(r[-1]['mass_residual_kg_m2']),1e-7);self.assertLess(abs(r[-1]['heat_residual_J_m2']),.1)
    def test_dry_wet_recovery(self):
        c=UnifiedColumn(.04,6);r,p=c.integrate(0,2,7200,60,lambda t:(Boundary(2,-50000 if t<=3600 else 0),Boundary(2,-50000 if t<=3600 else 0)),[3600]);self.assertLess(r[1]['net_water_kg_m2'],-1.);self.assertLess(abs(r[-1]['net_water_kg_m2']),1e-6);self.assertLess(abs(r[-1]['heave_mm']),1e-6)
    def test_boundary_conservation(self):
        c=UnifiedColumn(.04,5);r,p=c.integrate(0,.2,600,30,lambda t:(Boundary(-1),Boundary(.2)));self.assertEqual(r[-1]['net_water_kg_m2'],0.);self.assertLess(abs(r[-1]['mass_residual_kg_m2']),1e-7)
    def test_parameter_validation(self):
        for k,v in [('suction_scale',0),('pressure_shift',1.5),('residual_saturation',1),('air_entry',120000)]:
            with self.assertRaises(ValueError):UnifiedSoil(**{k:v})
