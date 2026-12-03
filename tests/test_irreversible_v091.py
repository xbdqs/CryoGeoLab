import unittest
import numpy as np
from cryogeolab.dynamic_benchmark import setup
from cryogeolab.mechanical1d import MechanicalColumn,MechanicalLaw
from cryogeolab.irreversible1d import CollapseLaw,HistoryColumn,integrate
from cryogeolab.mechanical_adaptive import MechanicalControl
from cryogeolab.open1d import OpenBoundary
from cryogeolab.irreversible_benchmark import slopes

class IrreversibleTests(unittest.TestCase):
    def make(self,enabled=True):
        s=setup('dynamic');h=np.full(6,float(s.from_water(.25)));law=MechanicalLaw(modulus_pa=5e6,load_pa=50000);c=HistoryColumn(.04,6,s,law,h,CollapseLaw(2.5,50,enabled=enabled),gravity=False);return c,h
    def test_data_support(self):
        d,_=slopes();self.assertEqual(len(d),118);self.assertEqual(d.source_id.nunique(),9);self.assertTrue((d.slope_pct>=0).all())
    def test_law(self):
        self.assertAlmostEqual(CollapseLaw(2.5,100).coefficient,2*CollapseLaw(2.5,50).coefficient)
        self.assertEqual(CollapseLaw(2.5,25).coefficient,0)
        with self.assertRaises(ValueError):CollapseLaw(2.5,200)
    def test_local_history(self):
        c,h=self.make();t=np.full(6,-1.);c.soil.initialize(h,t);a=c.soil;I=a.previous_ice.copy();b=a.committed(h,np.ones(6));np.testing.assert_allclose(b.permanent,b.collapse.coefficient*I);np.testing.assert_allclose(b.melted,I);self.assertTrue(np.all(b.permanent>0));np.testing.assert_allclose(a.permanent,0);np.testing.assert_allclose(b.state(h,np.ones(6))['stress'],50000,atol=1e-8)
    def test_partial_thaw_implicit(self):
        c,h=self.make();c.soil.initialize(h,np.full(6,-2.));a=c.soil;d=a.state(h,np.full(6,-.05));self.assertTrue(np.all(d['plastic']>0));np.testing.assert_allclose(d['plastic'],a.collapse.coefficient*(a.previous_ice-d['I']));np.testing.assert_allclose(d['stress'],50000,atol=1e-8);np.testing.assert_allclose(d['J']*d['f'][:,0],1-c.soil.base.saturated)
    def test_refreeze_no_recovery(self):
        c,h=self.make();c.soil.initialize(h,np.full(6,-1.));a=c.soil.committed(h,np.ones(6));b=a.committed(h,np.full(6,-1.));np.testing.assert_allclose(a.permanent,b.permanent);d=b.committed(h,np.ones(6));self.assertTrue(np.all(d.permanent>b.permanent));np.testing.assert_allclose(d.permanent,d.melted*d.collapse.coefficient)
    def test_disabled_equivalence(self):
        c,h=self.make(False);t=np.full(6,-1.);c.soil.initialize(h,t);base=MechanicalColumn(.04,6,c.soil.base,c.soil.law,h,gravity=False);u=np.full(6,-.1)
        for key in ('e','W','H','K','I'):np.testing.assert_allclose(c.soil.state(h,u)[key],base.soil.state(h,u)[key],atol=1e-12)
    def test_trial_isolation(self):
        c,h=self.make();t=np.full(6,-1.);c.soil.initialize(h,t);fork=c.fork();fork.step(h,t,20,OpenBoundary(2),OpenBoundary(2));self.assertTrue(np.any(fork.soil.permanent>0));np.testing.assert_allclose(c.soil.permanent,0);np.testing.assert_allclose(c.soil.previous_ice,c.soil.state(h,t)['I'])
    def test_conservative_thaw(self):
        c,h=self.make();t=np.full(6,-.5);c.soil.initialize(h,t);s,p,tr,bud=integrate(c,h,t,90,(OpenBoundary(2),OpenBoundary(2)),MechanicalControl(min_dt=.001));self.assertEqual(s['status'],'ok');self.assertTrue(all(x['error_ratio']<=1 for x in tr if x['accepted']));self.assertLess(abs(sum(x['water_change_m']-x['water_boundary_m'] for x in bud)),1e-9);self.assertLess(abs(sum(x['energy_change_J_m2']-x['energy_boundary_J_m2'] for x in bud)),.01);np.testing.assert_allclose(c.soil.permanent,c.soil.collapse.coefficient*c.soil.melted,atol=1e-12)
    def test_failed_step_no_commit(self):
        c,h=self.make();t=np.full(6,-1.);c.soil.initialize(h,t);a=c.soil
        with self.assertRaises(RuntimeError):c.step(h,t,20,OpenBoundary(2),OpenBoundary(2),maxiter=0)
        self.assertIs(c.soil,a)
