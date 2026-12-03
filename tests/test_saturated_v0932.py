import unittest
import numpy as np
from dataclasses import replace
from cryogeolab.saturated1d import *
from cryogeolab.multiphase1d import saturated_cell
class TestSaturated(unittest.TestCase):
    def test_warm_initial(self):
        a=SaturatedSoil().state(0,2);self.assertAlmostEqual(a['m'],320);self.assertAlmostEqual(a['J'],1);self.assertEqual(a['I'],0)
    def test_mass_volume(self):
        a=SaturatedSoil().state(np.array([0.,2e4,1e5]),np.array([2.,-.1,-.5]));np.testing.assert_allclose(a['vl']+a['vi'],a['J']-.68,atol=1e-14);np.testing.assert_allclose(a['L']+a['I'],a['m']);np.testing.assert_allclose(a['n'],(a['vl']+a['vi'])/a['J'])
    def test_gcc(self):
        a=SaturatedSoil().state(2e4,-.2);self.assertAlmostEqual(a['pi']/RHO_I-a['p']/RHO+LF*a['t']/T0,0,places=10)
    def test_rigid(self):
        a=SaturatedSoil(rigid=True).state(2e4,-.2);self.assertEqual(a['J'],1.)
    def test_stress(self):
        s=SaturatedSoil(load=1e4);a=s.state(2e4,-.2);self.assertAlmostEqual(s.modulus*a['e']+s.load,s.biot*a['mix'])
    def test_invalid_pressure(self):
        with self.assertRaises(ValueError):SaturatedSoil().state(-102000.,.2)
    def test_equilibrium(self):
        c=SaturatedColumn(.1,4);r,_=c.integrate(0,2,100,20,lambda t:(Boundary(2,0),Boundary(2,0)));self.assertLess(abs(r[-1]['heave_mm']),1e-10);self.assertLess(abs(r[-1]['net_water_kg_m2']),1e-10)
    def test_closed_freeze(self):
        c=SaturatedColumn(.04,4);r,_=c.integrate(0,.2,600,30,lambda t:(Boundary(-.2),Boundary(.2)));self.assertGreater(r[-1]['ice_kg_m2'],0);self.assertLess(abs(r[-1]['mass_residual_kg_m2']),1e-8);self.assertLess(abs(r[-1]['heat_residual_J_m2']),.01)
    def test_open_freeze(self):
        c=SaturatedColumn(.04,4);r,_=c.integrate(0,.2,600,30,lambda t:(Boundary(-.2),Boundary(.2,0)));self.assertLess(r[-1]['net_water_kg_m2'],0);self.assertLess(abs(r[-1]['mass_residual_kg_m2']),1e-8)
    def test_cell_reference(self):
        s=SaturatedSoil();c=SaturatedColumn(.005,1,s);r,p=c.integrate(0,.2,300,3,lambda t:(Boundary(-.2),Boundary(-.2)));a=p[-1];ref=saturated_cell(a['t'],a['x'],n0=s.n0,modulus_pa=s.modulus);self.assertLess(abs(a['p']-ref['pw_pa']),.01)
    def test_zero_hydraulic_conductivity(self):
        c=SaturatedColumn(.1,3,SaturatedSoil(ks=0));a=c.soil.state([0,100,200],[2,2,2]);q,_=c.flux(a,Boundary(2,0),Boundary(2,0));self.assertEqual(np.max(abs(q)),0.)
