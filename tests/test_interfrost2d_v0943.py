import unittest
import numpy as np
from numpy.testing import assert_allclose
from cryogeolab.interfrost2d import *
class TestInterFrost(unittest.TestCase):
    def test_parameters(self):
        self.assertAlmostEqual(K0,0.00071126603458,places=13)
        assert_allclose(saturation(np.array([-5.,0.,5.])),[.05,1,1]);assert_allclose(permeability(np.array([-5.,5.])),[K0*1e-6,K0])
    def test_heat_primitive(self):
        t=np.array([-3.,-.4,-.1,.1,3.]);eps=1e-5;s=saturation(t)
        dsdT=np.where(t<0,-2*t/W**2*(s-SR),0.)
        assert_allclose((enthalpy(t+eps)-enthalpy(t-eps))/(2*eps),capacity(t)+N*RI*L*dsdT,rtol=2e-8)
    def test_geometry(self):
        a=InterFrost2D('TH2',.03,36,12);b=InterFrost2D('TH3',.06,24,24)
        self.assertAlmostEqual((a.initial_temperature()<0).sum()*a.grid.volume,1/9)
        self.assertTrue(np.array_equal(b.initial_temperature(),b.initial_temperature()[::-1,:]));self.assertTrue(np.all(b.initial_temperature()[11:13,:]==5))
    def test_steady(self):
        m=InterFrost2D('TH3',.09,12,12);t=np.full(m.grid.shape,5.);h=m.steady(t)
        assert_allclose(h,m.gradient*(1-m.grid.mesh[0]),atol=1e-15)
        self.assertAlmostEqual(m.metrics(h,t)['keq_m_s'],K0,places=14)
    def test_steady_frozen_inclusion(self):
        m=InterFrost2D('TH2',.03,18,6);t=m.initial_temperature();h=m.steady(t);qx,qy,_,_,qb,_=m.flux(h,t)
        self.assertLess(np.max(abs(m.net(qx,qy,qb))),1e-15)
    def test_warm_constant(self):
        m=InterFrost2D('TH2',.03,12,4);t=np.full(m.grid.shape,5.);h=m.steady(t);a,b,d=m.step(h,t,300)
        assert_allclose(a,h,atol=1e-12);assert_allclose(b,t,atol=1e-12);self.assertLess(abs(d['heat_residual_J']),1e-5)
    def test_thaw_budget(self):
        m=InterFrost2D('TH2',.03,18,6);t=m.initial_temperature();h=m.steady(t);a,b,d=m.step(h,t,60)
        self.assertLess(abs(d['water_residual_m3']),1e-9);self.assertLess(abs(d['heat_residual_J']),.1);self.assertGreater(b.min(),-5)
    def test_th3_budget(self):
        m=InterFrost2D('TH3',.09,12,12);t=m.initial_temperature();h=m.steady(t);a,b,d=m.step(h,t,60)
        self.assertLess(abs(d['water_residual_m3']),1e-9);self.assertLess(abs(d['heat_residual_J']),.1);assert_allclose(b,b[::-1,:],atol=1e-8)
