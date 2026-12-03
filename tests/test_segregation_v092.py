import unittest
import numpy as np
from cryogeolab.dynamic_benchmark import setup
from cryogeolab.mechanical1d import MechanicalLaw
from cryogeolab.irreversible1d import HistoryColumn,CollapseLaw
from cryogeolab.segregation1d import SegregationColumn,SegregationLaw,integrate
from cryogeolab.segregation_benchmark import analytic
from cryogeolab.mechanical_adaptive import MechanicalControl
from cryogeolab.open1d import OpenBoundary

class SegregationTests(unittest.TestCase):
    def make(self,sp=2e-10,t=None):
        s=setup('dynamic');h=np.full(8,s.from_water(.25));law=MechanicalLaw(modulus_pa=5e6,load_pa=50000);c=SegregationColumn(.04,8,s,law,h,CollapseLaw(2.5,50),SegregationLaw(sp=sp));t=np.linspace(-.9,.9,8) if t is None else np.broadcast_to(t,h.shape).copy();c.soil.initialize(h,t);return c,h,t
    def test_parameters(self):
        for kw in ({'sp':-1},{'stress_scale_pa':0},{'warm':0},{'melt_rate':-1}):
            with self.assertRaises(ValueError):SegregationLaw(**kw)
    def test_sp_quadrature(self):
        r=analytic();self.assertLess(r[-1]['relative_error'],1e-4);self.assertAlmostEqual(r[0]['relative_error']/r[1]['relative_error'],4.)
    def test_load_and_band(self):
        s=SegregationLaw();a=s.growth_rate(np.array([-2,-.5,0]),100.,1.,25000);b=s.growth_rate(np.array([-2,-.5,0]),100.,1.,100000);self.assertEqual(a[0],0);self.assertEqual(a[-1],0);self.assertGreater(a[1],b[1]);self.assertEqual(s.growth_rate(-.5,-100,1,0),0)
    def test_disabled(self):
        c,h,t=self.make(0);a=HistoryColumn(.04,8,c.soil.base,c.soil.law,h,c.soil.collapse,gravity=False);a.soil.initialize(h,t);b=(OpenBoundary(-1),OpenBoundary(1));x,y,_=a.step(h,t,1,*b);u,v,_=c.step(h,t,1,*b);np.testing.assert_allclose(x,u,atol=1e-10);np.testing.assert_allclose(y,v,atol=1e-10);np.testing.assert_allclose(c.soil.lens,0)
    def test_local_growth_mass_heat(self):
        c,h,t=self.make();a=c.soil.state(h,t);u,v,m,wr,er=c.local_transfer(h,t,5,OpenBoundary(-1),OpenBoundary(1));d=m.state(u,v);self.assertGreater(m.lens.sum(),0);np.testing.assert_allclose(d['W'],a['W'],atol=3e-12,rtol=0);np.testing.assert_allclose(d['H'],a['H'],atol=5e-5,rtol=0);np.testing.assert_allclose(m.grown-m.lens_melted,m.lens,atol=1e-15);np.testing.assert_allclose(d['J']-d['matrix_J'],m.lens*1000/917,atol=1e-15);np.testing.assert_allclose(d['f'].sum(axis=1),1);np.testing.assert_allclose(d['J']*d['f'][:,0],.55);np.testing.assert_allclose(c.soil.lens,0)
    def test_local_melt(self):
        c,h,t=self.make(t=1.);c.soil.lens=np.full(8,.001);c.soil.grown=c.soil.lens.copy();a=c.soil.state(h,t);u,v,m,_,_=c.local_transfer(h,t,5,OpenBoundary(1),OpenBoundary(1));d=m.state(u,v);self.assertTrue(np.all(m.lens<c.soil.lens));np.testing.assert_allclose(d['W'],a['W'],atol=3e-12,rtol=0);np.testing.assert_allclose(d['H'],a['H'],atol=5e-5,rtol=0);np.testing.assert_allclose(m.grown-m.lens_melted,m.lens,atol=1e-15)
    def test_fork_isolation(self):
        c,h,t=self.make();d=c.fork();d.step(h,t,2,OpenBoundary(-1),OpenBoundary(1));self.assertGreater(d.soil.lens.sum(),0);self.assertEqual(c.soil.lens.sum(),0)
    def test_failed_step_atomic(self):
        c,h,t=self.make();a=c.soil
        with self.assertRaises(RuntimeError):c.step(h,t,5,OpenBoundary(-1),OpenBoundary(1),maxiter=0)
        self.assertIs(c.soil,a)
    def test_adaptive_budget(self):
        c,h,t=self.make();s,p,tr,b=integrate(c,h,t,10,(OpenBoundary(-1),OpenBoundary(1)),MechanicalControl(min_dt=.001));self.assertEqual(s['status'],'ok');self.assertGreater(c.soil.grown.sum(),0);self.assertLess(abs(sum(x['water_change_m']-x['water_boundary_m'] for x in b)),1e-9);self.assertLess(abs(sum(x['energy_change_J_m2']-x['energy_boundary_J_m2'] for x in b)),.01);self.assertTrue(all(x['error_ratio']<=1 for x in tr if x['accepted']))
