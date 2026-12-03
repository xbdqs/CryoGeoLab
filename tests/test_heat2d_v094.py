import unittest
import numpy as np
from cryogeolab.heat2d import Grid2D, Boundary, EnthalpyField, Heat2D
from cryogeolab.heat1d import HeatColumn, PhaseLaw

D=lambda v:Boundary('temperature',v)
F=lambda v:Boundary('flux',v)

class TestHeat2D(unittest.TestCase):
    def setUp(self): self.g=Grid2D(.4,.3,8,6)
    def solver(self,latent=0.,kx=1.5,kz=None): return Heat2D(self.g,EnthalpyField(self.g,2e6,latent),kx,kz)
    def test_grid(self):
        g=self.g; self.assertEqual(g.mesh[0].shape,(6,8));self.assertAlmostEqual(g.volume*g.nx*g.nz,.12)
        self.assertAlmostEqual(g.x[0],.025);self.assertAlmostEqual(g.z[-1],.275)
    def test_invalid_inputs(self):
        with self.assertRaises(ValueError): Grid2D(0,.3,8,6)
        with self.assertRaises(ValueError): Grid2D(1,.3,8.1,6)
        with self.assertRaises(ValueError): self.solver(kx=0.)
        with self.assertRaises(ValueError): EnthalpyField(self.g,latent=-1.)
        with self.assertRaises(ValueError): EnthalpyField(self.g,solidus=0,liquidus=0)
        s=self.solver(); t=np.ones(self.g.shape)
        for dt,bc in [(0,{}),(1,{'foo':D(1)}),(1,{'left':Boundary('bad',0)}),(1,{'left':D(np.nan)})]:
            with self.assertRaises(ValueError): s.step(t,dt,bc)
        with self.assertRaises(ValueError): s.step(t,1,{},source=np.nan)
    def test_phase_derivative(self):
        law=EnthalpyField(self.g,2e6,6e7); t=np.linspace(-1.2,.2,48).reshape(self.g.shape); d=1e-6
        np.testing.assert_allclose((law.enthalpy(t+d)-law.enthalpy(t-d))/(2*d),law.apparent_capacity(t),rtol=1e-7,atol=.01)
    def test_uniform_insulated(self):
        s=self.solver(6e7); t=np.full(self.g.shape,-.4); u,log=s.step(t,300,{})
        np.testing.assert_array_equal(u,t);self.assertEqual(log['residual'],0.)
    def test_face_rates_and_cancellation(self):
        g=self.g;s=self.solver(kx=2.,kz=3.);x,z=g.mesh;t=2*x-3*z
        fx,fz,b=s.face_rates(t,dict(left=D(-3*g.z),right=D(.8-3*g.z),bottom=F(9),top=F(-9)))
        np.testing.assert_allclose(fx,-4*g.dz,atol=1e-12);np.testing.assert_allclose(fz,9*g.dx,atol=1e-12)
        np.testing.assert_allclose(b['left'],-4*g.dz,atol=1e-12);np.testing.assert_allclose(b['right'],4*g.dz,atol=1e-12)
        self.assertAlmostEqual(sum(map(np.sum,b.values())),0.)
        np.testing.assert_allclose(s.A.sum(axis=1),0.,atol=1e-12)
    def test_harmonic_interface(self):
        x,z=self.g.mesh;s=self.solver(kx=np.where(x<.2,1.,3.))
        self.assertAlmostEqual(s.gx[0,3],1.5*self.g.dz/self.g.dx)
        self.assertAlmostEqual(s.gz[0,0],1.*self.g.dx/self.g.dz)
    def test_source_and_flux_budget(self):
        g=self.g;s=self.solver(6e7);t=np.full(g.shape,-.6)
        u,log=s.step(t,600,dict(top=F(10.),left=F(7.)),source=100.)
        want=600*(10*g.width+7*g.height+100*g.width*g.height)
        self.assertAlmostEqual(log['energy_change'],want,places=5);self.assertLess(abs(log['residual']),1e-5)
        self.assertTrue(np.all(u>t))
    def test_phase_crossing(self):
        s=self.solver(6e7);t=np.full(self.g.shape,-1.5)
        q=(6e7+4e6)/3600;u,log=s.step(t,3600,{},q)
        np.testing.assert_allclose(u,.5,atol=1e-10);self.assertLess(abs(log['residual']),1e-5)
    def test_cosine_exact_discrete(self):
        g=self.g;s=self.solver(kx=1.5,kz=.8);x,z=g.mesh;dt=600.;t=2+np.cos(np.pi*x/g.width)*np.cos(np.pi*z/g.height)
        lam=(4*1.5*np.sin(np.pi/(2*g.nx))**2/g.dx**2+4*.8*np.sin(np.pi/(2*g.nz))**2/g.dz**2)/2e6
        u,_=s.step(t,dt,{});np.testing.assert_allclose(u,2+(t-2)/(1+dt*lam),atol=1e-11)
    def test_1d_reduction(self):
        g=self.g; s=self.solver(6e7);c=HeatColumn(g.height,g.nz,1.5,PhaseLaw(2e6,6e7));r=np.ones(g.nz);t=np.ones(g.shape)
        for _ in range(20):
            t,_=s.step(t,300,dict(bottom=D(1),top=D(-4)));r=c.step(r,300,1,-4)[0]
        np.testing.assert_allclose(t,np.broadcast_to(r[:,None],g.shape),atol=1e-8)
    def test_maximum_principle(self):
        s=self.solver(6e7);t=np.full(self.g.shape,.3);u,_=s.step(t,1800,dict(top=D(-3),bottom=D(1)))
        self.assertGreaterEqual(u.min(),-3);self.assertLessEqual(u.max(),1)
    def test_input_rollback(self):
        s=self.solver(6e7);t=np.full(self.g.shape,.3);old=t.copy()
        with self.assertRaises(RuntimeError):s.step(t,1800,dict(top=D(-3)),maxiter=1)
        np.testing.assert_array_equal(t,old)
    def test_reflection_symmetry(self):
        g=self.g;s=self.solver(6e7);t=np.ones(g.shape);top=np.where(abs(g.x-.2)<.1,-4.,1.)
        u,_=s.step(t,1200,dict(top=D(top)));np.testing.assert_allclose(u,u[:,::-1],atol=1e-11)
