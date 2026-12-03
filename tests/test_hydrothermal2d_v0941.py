import unittest
import numpy as np
from cryogeolab.hydrothermal2d import Hydrothermal2D, Grid2D, WaterBoundary, Boundary, harmonic
from cryogeolab.pressure1d import PressureSoil, PressureColumn
from cryogeolab.hydrothermal1d import Boundary as B1, RHO, LF

class TestHydrothermal2D(unittest.TestCase):
    def setUp(self):
        self.g=Grid2D(.2,.1,6,4);self.s=Hydrothermal2D(self.g);self.h=np.full(self.g.shape,-1.);self.t=np.ones(self.g.shape)
    def test_coloring(self):
        for ids,rr,cc,o in self.s.groups:self.assertEqual(len(rr),len(set(rr)))
    def test_harmonic_zero(self):
        np.testing.assert_allclose(harmonic(np.array([0.,2.,0.]),np.array([1.,2.,0.])),[0,2,0])
    def test_hydrostatic(self):
        h=-1-self.g.mesh[1];a,b,d=self.s.step(h,self.t,600)
        np.testing.assert_allclose(a,h,atol=1e-12);np.testing.assert_allclose(b,self.t,atol=1e-12)
    def test_gravity_sign(self):
        q=self.s.rates(self.h,self.t,self.s.compile({},{}))[1];self.assertTrue(np.all(q<0))
    def test_cancel_internal(self):
        rng=np.random.default_rng(1);q=rng.normal(size=(4,5));z=rng.normal(size=(3,6));b={s:np.zeros(len(i)) for s,i in self.s.indices.items()}
        self.assertAlmostEqual(self.s.net(q,z,b).sum(),0.,places=12)
    def test_head_hydrostatic(self):
        h=-1-self.g.mesh[1];bc={'bottom':WaterBoundary('head',-1.,1.),'top':WaterBoundary('head',-1-self.g.height,1.)}
        a,b,d=self.s.step(h,self.t,600,water=bc);np.testing.assert_allclose(a,h,atol=1e-12)
    def test_closed_freeze(self):
        h,t,d=self.s.step(self.h,self.t,600,heat={'top':Boundary('temperature',-4.)})
        self.assertLess(abs(d['water_residual']),1e-10);self.assertLess(abs(d['heat_residual']),1e-4)
        self.assertLess(t.min(),self.t.min());self.assertTrue(np.all(np.isfinite(h)))
    def test_inlet_energy(self):
        q=1e-8;bc={'left':WaterBoundary('flux',q,0.)};a,b,d=self.s.step(self.h,self.t,60,water=bc)
        self.assertAlmostEqual(d['water_left'],q*self.g.height*60,places=14)
        self.assertAlmostEqual(d['heat_left'],q*self.g.height*60*RHO*LF,places=9)
    def test_missing_inlet_temperature(self):
        with self.assertRaises(ValueError):self.s.step(self.h,self.t,1,water={'left':WaterBoundary('flux',1e-7)})
    def test_wrong_boundary(self):
        with self.assertRaises(ValueError):self.s.compile({'north':WaterBoundary()}, {})
    def test_immutable_inputs(self):
        h=self.h.copy();t=self.t.copy();self.s.step(h,t,600,heat={'top':Boundary('temperature',-4.)});np.testing.assert_array_equal(h,self.h);np.testing.assert_array_equal(t,self.t)
    def test_1d(self):
        c=PressureColumn(self.g.height,self.g.nz,self.s.soil,scheme='harmonic');h=self.h.copy();t=self.t.copy();a=h[::-1,0].copy();b=t[::-1,0].copy()
        for _ in range(4):
            a,b,_=c.step(a,b,60,B1(-3.,1e-8,-3.),B1(.5))
            h,t,_=self.s.step(h,t,60,{'top':WaterBoundary('flux',1e-8,-3.)},{'top':Boundary('temperature',-3.),'bottom':Boundary('temperature',.5)})
        np.testing.assert_allclose(h,np.broadcast_to(a[::-1,None],h.shape),atol=1e-6);np.testing.assert_allclose(t,np.broadcast_to(b[::-1,None],t.shape),atol=1e-7)
    def test_source_ledger(self):
        a,b,d=self.s.step(self.h,self.t,60,water_source=1e-7,heat_source=12.)
        self.assertAlmostEqual(d['water_source'],60*1e-7*.02,places=14);self.assertAlmostEqual(d['heat_source'],60*12*.02,places=10)
    def test_lateral_flow(self):
        s=Hydrothermal2D(self.g,gravity=False);h=-1-self.g.mesh[0];q=s.rates(h,self.t,s.compile({},{}))[0];self.assertTrue(np.all(q>0))
    def test_anisotropy(self):
        s=Hydrothermal2D(self.g,kx_factor=0);q=s.rates(self.h-self.g.mesh[0],self.t,s.compile({},{}))[0];self.assertTrue(np.all(q==0))
