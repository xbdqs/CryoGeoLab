import unittest
import numpy as np
from cryogeolab.reference_flux import direct_collocation_flux,isothermal_flux,two_layer_flux,local_flux
from cryogeolab.reference_benchmark import retention_derivative,manufactured,mms
from cryogeolab.monotone1d import SmoothSoil

class ReferenceTests(unittest.TestCase):
    def setUp(self):self.s=SmoothSoil()
    def test_isothermal_warm(self):
        q,_,r=direct_collocation_flux(self.s,-2.,-5.,1.,1.,.003,tol=1e-7)
        self.assertLess(abs(q/isothermal_flux(self.s,-2,-5,1,.003)-1),1e-6);self.assertLess(r,1e-7)
    def test_isothermal_frozen(self):
        q,_,_=direct_collocation_flux(self.s,-5,-2,-.03,-.03,.003)
        self.assertLess(abs(q/isothermal_flux(self.s,-5,-2,-.03,.003)-1),1e-6)
    def test_hydrostatic(self):
        q,h,_=direct_collocation_flux(self.s,-1,-.9,-1,1,.1,1.)
        self.assertEqual(q,0);self.assertAlmostEqual(h,-.95)
    def test_two_layer_continuity(self):
        q,p=two_layer_flux(self.s,-4,-1,-.01,.01,.003)
        self.assertAlmostEqual(q,isothermal_flux(self.s,p,-1,.01,.0015),places=12)
        self.assertTrue(-4<p<-1)
    def test_inverse_reference_agrees(self):
        q,p=local_flux(self.s,-4,-1,-.01,.01,.003,rtol=1e-9)
        a,b,_=direct_collocation_flux(self.s,-4,-1,-.01,.01,.003,tol=1e-8)
        self.assertLess(abs(q/a-1),1e-5);self.assertLess(abs(p-b),1e-5)
    def test_storage_derivative(self):
        h=np.array([-20.,-1.,-.05,.3]);d=1e-6
        np.testing.assert_allclose(retention_derivative(self.s,h),(self.s.storage(h+d)-self.s.storage(h-d))/(2*d),rtol=1e-5,atol=1e-10)
    def test_manufactured_temporal_derivative(self):
        z=np.linspace(.01,.29,10);t=870.;d=.1
        for regime in ('frozen','warm'):
            h,T,*_=manufactured(self.s,z,t+d,regime);a=self.s.pressure_state(h,T);h,T,*_=manufactured(self.s,z,t-d,regime);b=self.s.pressure_state(h,T);*_,wt,Ht=manufactured(self.s,z,t,regime)
            np.testing.assert_allclose((a[0]-b[0])/(2*d),wt,rtol=1e-6,atol=1e-10);np.testing.assert_allclose((a[-1]-b[-1])/(2*d),Ht,rtol=1e-6,atol=1e-4)
    def test_mms_refines(self):
        for regime in ('frozen','warm'):
            a,_=mms(regime,10,180);b,_=mms(regime,20,90)
            self.assertLess(b['water_rmse'],a['water_rmse']);self.assertLess(b['temperature_rmse'],a['temperature_rmse'])
if __name__=='__main__':unittest.main()
