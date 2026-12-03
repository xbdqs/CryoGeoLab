import unittest
import numpy as np
from cryogeolab.heat2d import Grid2D
from cryogeolab.mechanical2d import Elastic2D
class TestElastic2D(unittest.TestCase):
 def setUp(self):self.m=Elastic2D(Grid2D(1,.6,8,6),1e7,.3)
 def test_zero(self):self.assertEqual(np.max(abs(self.m.solve()['u'])),0)
 def test_free_eigenstrain(self):
  m=self.m;e=.001;r=m.solve(e);np.testing.assert_allclose(r['u'],(1+.3)*e*m.nodes,atol=1e-14);np.testing.assert_allclose(r['stress'],0,atol=1e-7);np.testing.assert_allclose(r['stress_out'],-1e7*e,atol=1e-7)
 def test_constrained(self):
  m=self.m;e=.001;fixed={i:0. for i in range(m.K.shape[0])};r=m.solve(e,fixed);np.testing.assert_allclose(r['stress'][...,:2],-1e7*e/(1-2*.3));np.testing.assert_allclose(r['stress_out'],-1e7*e/(1-2*.3))
 def test_traction(self):
  m=self.m;p=-1e4;r=m.solve(top_traction=(0,p));np.testing.assert_allclose(r['stress'][...,1],p,atol=1e-7);np.testing.assert_allclose(r['stress'][...,0],0,atol=1e-7);np.testing.assert_allclose(r['u'][:,1],p*(1-.3**2)/1e7*m.nodes[:,1],atol=1e-13);np.testing.assert_allclose(r['force_balance'],0,atol=1e-7)
 def test_affine(self):
  m=self.m;A=np.array([[.001,.002],[-.003,.004]]);u=m.nodes@A.T;b=np.unique(np.r_[m.ids[0],m.ids[-1],m.ids[:,0],m.ids[:,-1]]);fix={2*j+k:u[j,k] for j in b for k in (0,1)};r=m.solve(fixed=fix);np.testing.assert_allclose(r['u'],u,atol=1e-13);np.testing.assert_allclose(r['strain'],np.broadcast_to([.001,.004,-.001],r['strain'].shape),atol=1e-13)
 def test_heterogeneous(self):
  g=self.m.grid;E=np.where(g.mesh[0]<.5,1e7,2e7);m=Elastic2D(g,E);r=m.solve(np.where(g.mesh[1]>.3,.002,0));self.assertLess(r['free_residual'],1e-7);self.assertGreater(r['energy_J_m'],0);np.testing.assert_allclose(r['force_balance'],0,atol=1e-7)
