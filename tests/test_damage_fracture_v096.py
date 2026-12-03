import unittest
import numpy as np
from cryogeolab.damage2d import DamageLaw,DamageTHM,thaw_increment
from cryogeolab.bondfracture2d import BondNetwork
from cryogeolab.heat2d import Grid2D,Boundary
from cryogeolab.pressure1d import PressureSoil
from cryogeolab.thm2d import THM2D,THMParameters

class TestDamage(unittest.TestCase):
 def test_analytic_exposure(self):
  p=DamageLaw();a=np.array([0.,.1,.5]);d=p.damage(a);np.testing.assert_allclose(d,.8*(1-np.exp(-6*a)));self.assertTrue(np.all(np.diff(d)>0));self.assertLess(d.max(),.8)
 def test_thaw_only(self):
  np.testing.assert_array_equal(thaw_increment([.2,.1,0],[.1,.2,0]),[.1,0,0])
 def test_factors(self):
  e,k=DamageLaw().factors([0.,.2]);self.assertEqual(e[0],1);self.assertEqual(k[0],1);self.assertLess(e[1],1);self.assertGreater(k[1],1)
 def test_zero_damage_reduction(self):
  g=Grid2D(.12,.12,4,4);soil=PressureSoil();a=DamageTHM(g,soil,1e7,law=DamageLaw(rate=0),gravity=False);b=THM2D(g,soil,1e7,gravity=False);s=a.initialize(-1,.5);t=b.initialize(-1,.5);heat={'top':Boundary('temperature',-.5)};s,r,d=a.step(s,30,heat=heat);t,_,_=b.step(t,30,heat=heat);np.testing.assert_allclose(s.h,t.h,atol=1e-13);np.testing.assert_allclose(s.T,t.T,atol=1e-13)
 def test_failed_step_history(self):
  a=DamageTHM(Grid2D(.12,.12,4,4),PressureSoil(),1e7);s=a.initialize(-1,.5)
  with self.assertRaises(RuntimeError):a.step(s,30,traction=(0,-1e4),max_outer=1)
  self.assertEqual(a.exposure.max(),0.)
 def test_stress_inhibition(self):
  a=DamageTHM(Grid2D(.12,.12,4,4),PressureSoil(),1e7,law=DamageLaw(stress_scale=10000));s=a.initialize(-1,-.2);I,_=a.kinetics(s,s.h,s.T,s.ev,s.lens,100);a._compression[:]=10000;J,_=a.kinetics(s,s.h,s.T,s.ev,s.lens,100);self.assertTrue(np.all(J<I))
class TestBonds(unittest.TestCase):
 def make(self):
  x=np.column_stack([a.ravel() for a in np.meshgrid(np.linspace(0,1,5),np.linspace(0,1,5))]);return BondNetwork(x,.4,E=1000,critical=.005)
 def test_affine_energy(self):
  a=self.make();u=np.column_stack([.001*a.x[:,0],np.zeros(len(a.x))]);r=a.equilibrium(dict(enumerate(u.ravel())));self.assertAlmostEqual(r['energy'],.5*1000*.001**2,places=12);self.assertLess(abs(r['force'].reshape(-1,2).sum(0)).max(),1e-12)
 def test_free_expansion(self):
  a=self.make();r=a.equilibrium({0:0,1:0,9:0},eigen=.001);self.assertLess(r['energy'],1e-20);self.assertLess(abs(r['stretch']).max(),1e-10)
 def test_rigid_translation(self):
  a=self.make();r=a.equilibrium(dict(enumerate(np.tile([.1,.2],len(a.x)))));self.assertLess(r['energy'],1e-20)
 def test_notch(self):
  a=self.make();a.notch(.375,.5);self.assertGreater((~a.active).sum(),0);self.assertTrue(np.all(a.damage()>=0))
 def test_irreversibility_energy(self):
  a=self.make();fixed=dict(enumerate(np.column_stack([.006*a.x[:,0],np.zeros(len(a.x))]).ravel()));r=a.advance(fixed);self.assertGreater(r['broken'],0);self.assertGreater(r['released'],0);self.assertAlmostEqual(r['energy_identity'],0,places=12);b=a.active.copy();a.advance(dict(enumerate(np.zeros(2*len(a.x)))));np.testing.assert_array_equal(a.active,b)
 def test_compression_not_break(self):
  a=self.make();r=a.advance(dict(enumerate(np.column_stack([-.01*a.x[:,0],np.zeros(len(a.x))]).ravel())));self.assertEqual(r['broken'],0)
