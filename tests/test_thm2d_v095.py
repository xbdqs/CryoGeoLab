import unittest
import numpy as np
from dataclasses import replace
from cryogeolab.thm2d import THM2D,THMParameters,ICE_RATIO
from cryogeolab.heat2d import Grid2D,Boundary
from cryogeolab.hydrothermal2d import Hydrothermal2D
from cryogeolab.pressure1d import PressureSoil

class TestTHM2D(unittest.TestCase):
 def make(self,p=THMParameters()):
  g=Grid2D(.12,.12,4,4);s=THM2D(g,PressureSoil(),10e6,params=p,gravity=False,kink_aware=True);return s,s.initialize(-1.,.5)
 def test_uniform_equilibrium(self):
  s,a=self.make();b,r,d=s.step(a,30);np.testing.assert_allclose(b.h,a.h,atol=1e-12);np.testing.assert_allclose(b.T,a.T,atol=1e-12);self.assertLess(abs(d['water_residual']),1e-12);self.assertEqual(d['outer'],1)
 def test_storage_independent(self):
  s,a=self.make();a.ev[:]=.004;a.lens[:]=.001;w,l,i,H=s.storage(a);base=s.soil.storage(a.h);scale=(s.porosity+s.p.biot*.004-ICE_RATIO*.001)/s.porosity;np.testing.assert_allclose(w,scale*base+.001);np.testing.assert_allclose(w,l+i+a.lens);np.testing.assert_allclose(H,s.soil.capacity*a.T+1000*333700*l)
 def test_no_feedback_reduction(self):
  s,a=self.make(THMParameters(feedback=False,growth=0,biot=0));heat={'top':Boundary('temperature',-.3)};b,r,d=s.step(a,50,heat=heat);f=Hydrothermal2D(s.g,s.soil,gravity=False);h,t,_=f.step(a.h,a.T,50,heat=heat);np.testing.assert_allclose(b.h,h,atol=1e-10);np.testing.assert_allclose(b.T,t,atol=1e-10)
 def test_pressure_feedback_load(self):
  s,a=self.make(THMParameters(growth=0));b,r,d=s.step(a,30,traction=(0.,-1e4));self.assertTrue(np.all(b.h>a.h));self.assertLess(b.ev.mean(),0);self.assertLess(abs(d['water_residual']),1e-11);self.assertLess(r['free_residual'],1e-8)
 def test_kinetics_bounds(self):
  s,a=self.make();I,C=s.kinetics(a,a.h,np.full(s.g.shape,-.2),a.ev,a.lens,1e9);self.assertTrue(np.all(I>=0));self.assertTrue(np.all(I<=s.p.lens_max));self.assertTrue(np.all(C==0));a.lens=I;In,Cn=s.kinetics(a,a.h,np.ones(s.g.shape),a.ev,a.lens,1000);self.assertTrue(np.all(In<I));np.testing.assert_allclose(Cn,s.p.collapse_fraction*ICE_RATIO*(I-In))
 def test_failed_step_state_unchanged(self):
  s,a=self.make();saved=[v.copy() for v in vars(a).values()];
  with self.assertRaises(RuntimeError):s.step(a,100,traction=(0,-10000),max_outer=1)
  for v,ref in zip(vars(a).values(),saved):np.testing.assert_array_equal(v,ref)
 def test_no_collapse(self):
  s,a=self.make(THMParameters(collapse_fraction=0));a.lens[:]=.005;I,C=s.kinetics(a,a.h,a.T,a.ev,a.lens,100);self.assertTrue(np.all(I<a.lens));self.assertTrue(np.all(C==0))
 def test_effective_stress_identity(self):
  s,a=self.make();a.h+=.2;r=s.elastic(a);np.testing.assert_allclose(r['effective_stress'][...,:2]-r['stress'][...,:2],np.broadcast_to(r['pore_term_Pa'][...,None],s.g.shape+(2,)),atol=1e-10)
