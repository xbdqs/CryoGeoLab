import unittest
import numpy as np
from scipy.integrate import quad
from cryogeolab.thermal import *
class TestTransport(unittest.TestCase):
    def test_volume_mass(self):
        f=phase_volumes(.5,.3,.1);self.assertAlmostEqual(sum(f),1);self.assertAlmostEqual(f[1]*RHO_W+f[2]*RHO_I,300)
    def test_overfilled(self):
        with self.assertRaises(ValueError):phase_volumes(.3,.3,0)
    def test_mixing_bounds(self):
        f=phase_volumes(.5,.3,.1);k=[3,.6,2.2,.025];a=thermal_mixing(f,k,'series');b=thermal_mixing(f,k);c=thermal_mixing(f,k,'parallel');self.assertTrue(a<=b<=c)
    def test_capacity(self):self.assertAlmostEqual(sensible_capacity([1,0,0,0],[2e6,4e6,1e6,1e3]),2e6)
    def test_impedance(self):self.assertAlmostEqual(ice_impedance(.5,1,2),.005)
    def test_impedance_invalid(self):
        with self.assertRaises(ValueError):ice_impedance(.5,1.1,2)
    def test_enthalpy_closure(self):
        e=EnthalpyCurve([-10,-2,-1],[.05,.1,.3],2e6);v=sum(quad(e.apparent_capacity,a,b)[0] for a,b in [(-10,-2),(-2,-1)]);self.assertAlmostEqual(v,e.enthalpy(-1),places=5)
    def test_no_extrapolation(self):self.assertTrue(np.isnan(EnthalpyCurve([-2,-1],[.1,.2],2e6).liquid(0)))
    def test_monotonicity(self):
        e=EnthalpyCurve([-10,-2,-1],[.05,.1,.3],2e6);self.assertTrue(np.all(e.apparent_capacity(np.linspace(-10,-1,100))>=2e6))
    def test_nonmonotone(self):
        with self.assertRaises(ValueError):EnthalpyCurve([-2,-1],[.2,.1],2e6)
