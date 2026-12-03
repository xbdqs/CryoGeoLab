import unittest
import numpy as np
from cryogeolab.dynamic1d import DynamicSoil,DynamicColumn
from cryogeolab.hydrothermal1d import Boundary,RHO,LF,CW
from cryogeolab.pressure1d import PressureSoil,PressureColumn
class DynamicTests(unittest.TestCase):
    def test_phase_mass(self):
        s=DynamicSoil();w=np.array([.25,.25]);l=np.array([.25,.05]);f,k,c=s.thermal_state(w,l)
        np.testing.assert_allclose(f.sum(1),1);np.testing.assert_allclose(f[:,1]*1000+f[:,2]*917,1000*w)
        self.assertTrue(k[1]>k[0]);self.assertTrue(c[1]<c[0])
    def test_overfill(self):
        with self.assertRaises(ValueError):DynamicSoil().thermal_state(.45,.03)
    def test_positive_pressure(self):
        with self.assertRaises(ValueError):DynamicSoil().pressure_state(.1,2.)
    def test_energy_reference(self):
        s=DynamicSoil();h=s.from_water(.25);w,l,i,_,_,H=s.pressure_state(h,0.)
        self.assertAlmostEqual(float(H),float(RHO*LF*l))
    def test_equal_volume_capacity(self):
        a=DynamicSoil();b=DynamicSoil(density_aware=False);_,_,ca=a.thermal_state(.25,.04);_,_,cb=b.thermal_state(.25,.04)
        self.assertAlmostEqual(float(cb-ca),1200*.21*(1000/917-1),places=6)
    def test_constant_limit(self):
        s=DynamicSoil(dynamic_c=False,dynamic_k=False);c=DynamicColumn(.3,8,s);b=PressureColumn(.3,8,PressureSoil());h=s.from_water(np.full(8,.25));t=np.linspace(-2,2,8);bc=(Boundary(-3),Boundary(2))
        for a,v in zip(c.fluxes(h,t,*bc),b.fluxes(h,t,*bc)):np.testing.assert_allclose(a,v,rtol=1e-13,atol=1e-13)
    def test_closed_conservation(self):
        s=DynamicSoil();c=DynamicColumn(.3,12,s);h=s.from_water(np.full(12,.25));t=np.ones(12)*2
        _,_,d=c.step(h,t,30,Boundary(-3),Boundary(2),tol=1e-8)
        self.assertLess(abs(d['water_change_m']-d['water_boundary_m']),1e-9);self.assertLess(abs(d['energy_change_J_m2']-d['energy_boundary_J_m2']),1e-3)
    def test_advective_reference(self):
        s=DynamicSoil();c=DynamicColumn(.3,8,s);h=s.from_water(np.full(8,.25));t=np.full(8,2.);q,f,*_=c.fluxes(h,t,Boundary(None,1e-7,4.),Boundary(None,1e-7))
        self.assertAlmostEqual(f[0],RHO*1e-7*(LF+CW*4));self.assertAlmostEqual(f[-1],RHO*1e-7*(LF+CW*2))
    def test_warm_uniform(self):
        s=DynamicSoil();c=DynamicColumn(.3,8,s,gravity=False);h=s.from_water(np.full(8,.25));t=np.full(8,2.);a,b,d=c.step(h,t,60,Boundary(2),Boundary(2));np.testing.assert_allclose(a,h);np.testing.assert_allclose(b,t)
