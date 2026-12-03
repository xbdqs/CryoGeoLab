import unittest
import numpy as np
from cryogeolab.adaptive1d import ErrorControl,front_depth,integrate,bounded_step
from cryogeolab.monotone_benchmark import make
from cryogeolab.hydrothermal1d import Boundary
from cryogeolab.moving_mms import exact
from cryogeolab.monotone1d import SmoothSoil
class AdaptiveTests(unittest.TestCase):
    def test_front(self):
        self.assertAlmostEqual(front_depth([.25,.75],[-1,1],1,-2,2),.5)
        self.assertTrue(np.isnan(front_depth([.25,.75],[1,-1],1,2,-2)))
    def test_invalid(self):
        with self.assertRaises(ValueError):ErrorControl(water=0)
    def test_conservative(self):
        c=make('split_path',10,24);h=c.soil.from_water(np.full(10,.25));t=np.full(10,2.);b=(Boundary(-3),Boundary(2));s,p,r,d=integrate(c,h,t,120,lambda _:b,checkpoints=[30,60])
        self.assertEqual(s['status'],'ok');self.assertEqual([v[0] for v in p],[30,60,120]);self.assertTrue(all(x['error_ratio']<=1 for x in r if x['accepted']));self.assertEqual(len(d),2*sum(x['accepted'] for x in r));self.assertLess(abs(sum(x['water_change_m']-x['water_boundary_m'] for x in d)),1e-8)
    def test_rejection(self):
        c=make('split_path',80,24);h=c.soil.from_water(np.full(80,.25));t=np.full(80,2.);b=(Boundary(-3),Boundary(2));s,p,r,d=integrate(c,h,t,30,lambda _:b,ErrorControl(temperature=.005),initial_dt=30)
        self.assertEqual(s['status'],'ok');self.assertTrue(any(not x['accepted'] for x in r))
    def test_bounded_retry(self):
        class Fake:
            def step(self,h,t,dt,*b,tol):
                if tol<1e-8:raise RuntimeError('line search failed; residual=1.04e-09; iter=8')
                return h,t,{'max_residual':1.04e-9}
        a,b,d,retry=bounded_step(Fake(),0,0,1,(None,None),ErrorControl(newton_tol=1e-9,residual_cap=1e-8));self.assertTrue(retry)
        with self.assertRaises(RuntimeError):bounded_step(Fake(),0,0,1,(None,None),ErrorControl(newton_tol=1e-9,residual_cap=1e-9))
    def test_moving_derivatives(self):
        s=SmoothSoil(freeze_width=.05);z=np.linspace(.02,.28,20);t=900.;h,T,q,f,wt,Ht=exact(s,z,t);a=exact(s,z,t+.01);b=exact(s,z,t-.01);wa,*_,Ha=s.pressure_state(a[0],a[1]);wb,*_,Hb=s.pressure_state(b[0],b[1]);np.testing.assert_allclose(wt,(wa-wb)/.02,atol=1e-10);np.testing.assert_allclose(Ht,(Ha-Hb)/.02,atol=.01)
