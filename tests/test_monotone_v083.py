import unittest
import numpy as np
from scipy.integrate import quad
from cryogeolab.monotone1d import KirchhoffColumn,SeriesKirchhoffColumn,SmoothSoil
from cryogeolab.pressure1d import PressureSoil
from cryogeolab.hydrothermal1d import Boundary,BETA
from cryogeolab.monotone_benchmark import audit,faces
class MonotoneTests(unittest.TestCase):
    def test_original_state(self):
        h=np.array([-3.,-.1,1.]);t=np.array([-1.,0.,2.])
        for a,b in zip(SmoothSoil().pressure_state(h,t),PressureSoil().pressure_state(h,t)):np.testing.assert_allclose(a,b,rtol=1e-13)
    def test_smoothing_endpoints(self):
        s=SmoothSoil(freeze_width=.1);np.testing.assert_allclose(s.suction([-1,-.1,0,1]),BETA*np.array([-1,-.1,0,0]));self.assertTrue(np.all(np.diff(s.suction(np.linspace(-.1,0,100)))>=0))
    def test_invalid_width(self):
        with self.assertRaises(ValueError):SmoothSoil(freeze_width=-1)
    def test_integral_signed(self):
        c=KirchhoffColumn(.3,4,order=96);a,b,t=-100.,.1,-.3
        ref=quad(lambda h:float(c.conductivity_at(h,t)),a,b,points=[float(c.soil.suction(t)),0],epsabs=1e-22,epsrel=1e-12,limit=300)[0]
        self.assertLess(abs(c.integral(a,b,t)-ref)/ref,1e-5);self.assertEqual(c.integral(a,a,t),0);self.assertAlmostEqual(c.integral(a,b,t),-c.integral(b,a,t),places=15)
    def test_hydrostatic(self):
        c=KirchhoffColumn(.3,20,order=24);np.testing.assert_allclose(c.water_faces(1+c.z,np.ones(20)),0,atol=1e-16)
    def test_saturated_flow(self):
        c=KirchhoffColumn(.3,20,order=24);np.testing.assert_allclose(c.water_faces(np.ones(20),np.ones(20)),c.soil.ks,rtol=1e-12)
    def test_budget(self):
        c=KirchhoffColumn(.3,20,order=24);h=c.soil.from_water(np.full(20,.25));t=np.full(20,2.);a,b,d=c.advance(h,t,450,Boundary(-3),Boundary(2));self.assertLess(abs(d['water_change_m']-d['water_boundary_m']),1e-9);self.assertLess(abs(d['energy_change_J_m2']-d['energy_boundary_J_m2']),.01)
    def test_audit(self):
        a=audit();r=a[(a.scheme=='kirchhoff')&(a.order==24)&(a.group=='all')].iloc[0];self.assertEqual(r.violations,0)
    def test_batch_matches_solver(self):
        from cryogeolab.monotone_benchmark import make
        h=np.array([[-2.,-.4],[-.2,-4.]]);t=np.array([[-1.,.2],[-2.,-1.]])
        for scheme in ('harmonic','geometric','path','split_path','kirchhoff'):
            c=make(scheme,2);ref=[c.fluxes(a,b,Boundary(),Boundary())[0][1] for a,b in zip(h,t)];np.testing.assert_allclose(faces(c,h,t),ref,rtol=1e-13,atol=1e-20)

    def test_series_equal_temperature(self):
        a=KirchhoffColumn(.3,3,order=24);b=SeriesKirchhoffColumn(.3,3,order=24);h=np.array([-1.,-.2,-3.]);t=np.full(3,-1.);np.testing.assert_allclose(a.water_faces(h,t),b.water_faces(h,t),rtol=1e-13,atol=1e-20)
    def test_series_hydrostatic(self):
        c=SeriesKirchhoffColumn(.3,20,order=24);t=np.linspace(-2,1,20);h=1+c.z-c.soil.suction(t);np.testing.assert_allclose(c.water_faces(h,t),0,atol=1e-15)
