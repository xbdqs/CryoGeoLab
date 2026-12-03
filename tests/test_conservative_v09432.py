import unittest
import numpy as np
from numpy.testing import assert_allclose
from cryogeolab.interfrost_conservative import ConservativeInterFrost2D
from cryogeolab.interfrost2d import RHO,L

class TestConservative(unittest.TestCase):
    def model(self,offset=0):return ConservativeInterFrost2D('TH2',.03,18,6,offset)
    def test_storage_shift(self):
        a,b=self.model(),self.model(1e6);t=a.initial_temperature();h=a.steady(t);m,e=a.storage(h,t);n,f=b.storage(h,t)
        assert_allclose(m,n,rtol=0,atol=0);assert_allclose(f-e,1e6*m,rtol=1e-14)
    def test_flux_shift(self):
        a,b=self.model(),self.model(1e6);t=a.initial_temperature();h=a.steady(t);x,z,fx,fz,q,f=a.flux(h,t);xx,zz,gx,gz,qq,g=b.flux(h,t)
        assert_allclose(x,xx,atol=0);assert_allclose(gx-fx,1e6*RHO*x,atol=1e-10);assert_allclose(gz-fz,1e6*RHO*z,atol=1e-10)
        for k in q:assert_allclose(g[k]-f[k],1e6*RHO*q[k],atol=1e-10)
    def test_residual_identity(self):
        a,b=self.model(),self.model(1e6);t=a.initial_temperature();h=a.steady(t);tn=t+.13;hn=h+.002;dt=60
        def res(m):
            w,e=m.storage(h,t);ww,ee=m.storage(hn,tn);x,z,fx,fz,q,f=m.flux(hn,tn);fac=dt/m.grid.volume
            return ww-w-fac*RHO*m.net(x,z,q),ee-e-fac*m.net(fx,fz,f)
        r,s=res(a);u,v=res(b);assert_allclose(r,u,atol=0);assert_allclose(v-s,1e6*r,rtol=1e-11,atol=1e-6)
    def test_shifted_step(self):
        a,b=self.model(),self.model(1e6);t=a.initial_temperature();h=a.steady(t);x,y,d=a.step(h,t,60);xx,yy,e=b.step(h,t,60)
        assert_allclose(x,xx,atol=0,rtol=0);assert_allclose(y,yy,atol=0,rtol=0)
        self.assertLess(abs(e['heat_residual_J']),.1);self.assertLess(abs(d['water_residual_m3']),1e-9)
        self.assertAlmostEqual(e['heat_residual_J']-d['heat_residual_J'],1e6*RHO*d['water_residual_m3'],places=6)
    def test_warm(self):
        m=self.model();t=np.full(m.grid.shape,5.);h=m.steady(t);x,y,d=m.step(h,t,60);assert_allclose(x,h,atol=1e-12);assert_allclose(y,t,atol=1e-12)
    def test_mass_storage_path(self):
        m=self.model();h=np.zeros(m.grid.shape);t=np.full(m.grid.shape,-.5);m0,e0=m.storage(h,t);m1,e1=m.storage(h+.1,t+.4);mi,ei=m.storage(h+.1,t);mj,ej=m.storage(h,t+.4)
        assert_allclose((mi-m0)+(m1-mi),(mj-m0)+(m1-mj),atol=1e-13)
