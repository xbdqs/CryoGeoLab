import unittest
import numpy as np
from cryogeolab.heat1d import HeatColumn,PhaseLaw,TabulatedPhaseLaw
from cryogeolab.field_benchmark import harmonic,wave_metrics
from cryogeolab.heat_benchmark import analytical,simulate
import pandas as pd
class HeatTests(unittest.TestCase):
    def test_phase_derivative(self):
        p=PhaseLaw(2e6,2e7,-1,0);t=np.linspace(-1.2,.2,20);eps=1e-6
        np.testing.assert_allclose((p.enthalpy(t+eps)-p.enthalpy(t-eps))/(2*eps),p.apparent_capacity(t),rtol=1e-7)
    def test_uniform(self):
        c=HeatColumn(1,20,1.5,PhaseLaw(2e6,1e7));t,de,q,it=c.step(np.full(20,-.3),86400,-.3,-.3);np.testing.assert_allclose(t,-.3);self.assertEqual(de,0);self.assertEqual(q,0)
    def test_insulated(self):
        c=HeatColumn(1,20,2,PhaseLaw(2e6,2e7));t,de,q,it=c.step(np.linspace(-2,2,20),1800,None,None);self.assertLess(abs(de),.01);self.assertEqual(q,0)
    def test_steady_layered(self):
        c=HeatColumn(1,20,np.r_[np.ones(10),np.full(10,2.)],PhaseLaw());r=np.where(c.z<.5,c.z,.5+(c.z-.5)/2);t=10-10*r/.75;u,de,q,it=c.step(t,3600,10,0);np.testing.assert_allclose(u,t,atol=1e-10)
    def test_analytic(self):
        a,_=analytical();self.assertLess(a.relative_energy_residual.max(),1e-8);self.assertLess(a[a.case=='linear_sine'].iloc[-1].rmse_C,.001);b=a[a.case=='stefan_melting'].iloc[-1];self.assertLess(abs(b.front_m-b.exact_front_m),.003)
    def test_tabulated(self):
        p=TabulatedPhaseLaw([-10,-1,-.2],[0,.4,1],2e6,2e7);self.assertAlmostEqual(p.fraction(-20),0);self.assertAlmostEqual(p.fraction(0),1);self.assertGreaterEqual(p.apparent_capacity(-2),2e6)
    def test_no_interior_leakage(self):
        b=pd.DataFrame({'l':[0,1,2,3],'m':[1,2,3,4],'r':[2,2,2,2]});y,_=simulate(b,(0,.5,1),1e-6,2e7);b['m']=999;y2,_=simulate(b,(0,.5,1),1e-6,2e7);np.testing.assert_array_equal(y,y2)
    def test_constant_harmonic(self):
        _,z,r=harmonic(np.full(12,-.61));self.assertEqual(z,0);self.assertTrue(np.isnan(r));self.assertTrue(np.isnan(wave_metrics(1,z,.5)[2]))
    def test_invalid(self):
        with self.assertRaises(ValueError):HeatColumn(1,10,-1,PhaseLaw())
        with self.assertRaises(ValueError):PhaseLaw(latent=-1)
if __name__=='__main__':unittest.main()
