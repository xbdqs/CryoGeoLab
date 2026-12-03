import unittest
import numpy as np
from cryogeolab.mechanical1d import MechanicalColumn,MechanicalLaw,MaterialState
from cryogeolab.mechanical_adaptive import integrate,MechanicalControl
from cryogeolab.dynamic_benchmark import setup
from cryogeolab.open1d import OpenBoundary,OpenColumn
from cryogeolab.mechanical_benchmark import consolidation_case
class Mechanics(unittest.TestCase):
    def setUp(self):self.s=setup('dynamic');self.h=float(self.s.from_water(.25))
    def test_warm_elastic(self):
        a=MaterialState(self.s,MechanicalLaw(load_pa=10000),self.h).state(self.h,2);self.assertAlmostEqual(float(a['e']),-.005);self.assertAlmostEqual(float(a['stress']),10000)
    def test_stress_closure(self):
        a=MaterialState(self.s,MechanicalLaw(load_pa=5000),self.h).state(np.array([self.h-.1,self.h+.1]),np.array([-2.,1.]));np.testing.assert_allclose(a['stress'],5000,atol=1e-9)
    def test_volume_mass(self):
        a=MaterialState(self.s,MechanicalLaw(),self.h).state(self.h,-2);self.assertAlmostEqual(float(a['f'].sum()),1);self.assertAlmostEqual(float(a['J']*a['f'][0]),1-self.s.saturated);self.assertAlmostEqual(float(a['J']*(a['f'][1]+.917*a['f'][2])),float(a['W']))
    def test_rigid_reduction(self):
        c=MechanicalColumn(.1,5,self.s,MechanicalLaw(rigid=True),self.h);o=OpenColumn(.1,5,self.s,scheme='harmonic');h=np.linspace(self.h-.1,self.h+.1,5);t=np.linspace(-2,2,5);b=(OpenBoundary(-3),OpenBoundary(2,'head',head=self.h,inflow_temperature=2))
        for a,d in zip(c.fluxes(h,t,*b),o.fluxes(h,t,*b)):np.testing.assert_allclose(a,d,rtol=1e-12,atol=1e-8)
    def test_closed_conservation(self):
        c=MechanicalColumn(.04,8,self.s,MechanicalLaw(),self.h);h=np.full(8,self.h);t=np.full(8,2.);a,u,d=c.step(h,t,10,OpenBoundary(-3),OpenBoundary(2));self.assertLess(abs(d['water_change_m']),1e-9);self.assertLess(abs(d['energy_change_J_m2']-d['energy_boundary_J_m2']),.01)
    def test_open_conservation(self):
        c=MechanicalColumn(.04,8,self.s,MechanicalLaw(),self.h);h=np.full(8,self.h);t=np.full(8,2.);a,u,d=c.step(h,t,10,OpenBoundary(2),OpenBoundary(2,'flux',water_flux=-1e-7,inflow_temperature=4));self.assertAlmostEqual(d['water_boundary_m'],1e-6);self.assertLess(abs(d['water_change_m']-1e-6),1e-9)
    def test_invalid_pore(self):
        with self.assertRaises(ValueError):MaterialState(self.s,MechanicalLaw(eigen_factor=0),self.h).state(-.001,-3)
    def test_consolidation_refines(self):
        a=consolidation_case(20,60);b=consolidation_case(80,15);self.assertLess(abs(b['error']),abs(a['error']))
    def test_strain_control(self):
        c=MechanicalColumn(.04,8,self.s,MechanicalLaw(),self.h);h=np.full(8,self.h);t=np.full(8,2.);s,p,tr,bud=integrate(c,h,t,60,(OpenBoundary(-3),OpenBoundary(2)),MechanicalControl(min_dt=.001));self.assertEqual(s['status'],'ok');self.assertTrue(all(x['error_ratio']<=1 for x in tr if x['accepted']));self.assertIn('error_strain',tr[-1])
    def test_thaw_law_support(self):
        from cryogeolab.thaw_law import ThawCompressionLaw
        m=ThawCompressionLaw.fit([25,50,100],[2,4,6]);self.assertAlmostEqual(float(m.increment_pct(25,100)),4)
        with self.assertRaises(ValueError):m.strain_pct(200)
        with self.assertRaises(ValueError):m.increment_pct(100,25)
        self.assertAlmostEqual(float(m.strain_pct(200,allow_extrapolation=True)),8)
