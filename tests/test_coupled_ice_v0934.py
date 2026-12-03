import unittest
import numpy as np
from cryogeolab.coupled_ice1d import CoupledIceColumn,IceOptions,UnifiedSoil,Boundary,RHO,RHO_I,LF,T0
from cryogeolab.unified1d import UnifiedColumn

class TestCoupledIce(unittest.TestCase):
    def test_invalid_options(self):
        for kw in [{'cross':-1},{'sp':-1},{'reservoir_resistance':-1},{'melt_rate':float('nan')}]:
            with self.assertRaises(ValueError):IceOptions(**kw)
    def test_zero_storage_reduction(self):
        s=UnifiedSoil();p=np.array([-2e4,1e3]);t=np.array([-.5,.2]);a=s.state(p,t);b=CoupledIceColumn(.1,2,s).state(p,t,np.zeros(2))
        for k in a:np.testing.assert_allclose(a[k],b[k],rtol=2e-15,atol=1e-12)
    def test_zero_transient_reduction(self):
        b=lambda t:(Boundary(-.5),Boundary(.2,0));c=CoupledIceColumn(.1,8);r,_=c.integrate(0,.2,120,30,b);q,_=UnifiedColumn(.1,8).integrate(0,.2,120,30,b)
        for k in ['heave_mm','net_water_kg_m2','ice_kg_m2','net_heat_J_m2']:self.assertAlmostEqual(r[-1][k],q[-1][k],places=7)
    def test_lens_geometry(self):
        c=CoupledIceColumn(.1,2);s=np.array([2.,3.]);a=c.state([0,0],[-.5,-.4],s);np.testing.assert_allclose(a['J']-a['matrix_J'],s/RHO_I,atol=1e-15);np.testing.assert_allclose(a['vl']+a['vi']+a['va']+s/RHO_I+1-c.soil.n0,a['J'],atol=1e-15);np.testing.assert_allclose(a['m'],a['L']+a['matrix_I']+s)
    def test_cross_flux_direction(self):
        c=CoupledIceColumn(.1,2,options=IceOptions(.2));a=c.state([0,0],[-.5,.2],[0,0]);q,f=c.flux(a,Boundary(-.5),Boundary(.2));self.assertLess(q[1],0);self.assertEqual(q[0],0);self.assertEqual(q[-1],0)
        q0,_=CoupledIceColumn(.1,2).flux(a,Boundary(-.5),Boundary(.2));self.assertEqual(q0[1],0)
    def test_warm_cross_zero(self):
        c=CoupledIceColumn(.1,2,options=IceOptions(.5));np.testing.assert_array_equal(c.potential(np.array([1.,2.]),np.array([.1,2.])),[1.,2.])
    def test_growth_cap(self):
        c=CoupledIceColumn(.1,8,options=IceOptions(sp=1e-5));a=c.state(np.zeros(8),np.linspace(-.8,.2,8),np.zeros(8));g,m=c.increment(a,120,Boundary(-1),Boundary(.3));self.assertTrue(np.all(g<=.15*a['L']));self.assertTrue(np.all(g[a['t']>=0]==0));self.assertGreater(g.sum(),0);self.assertEqual(m.sum(),0)
    def test_sealed_budget(self):
        c=CoupledIceColumn(.1,10,options=IceOptions(.2,2e-10));r,p=c.integrate(0,.2,600,30,lambda t:(Boundary(-3),Boundary(.2)),[300]);self.assertEqual(r[-1]['net_water_kg_m2'],0);self.assertGreater(r[-1]['lens_kg_m2'],0);self.assertLess(abs(r[-1]['mass_residual_kg_m2']),1e-7);self.assertLess(abs(r[-1]['heat_residual_J_m2']),.1);self.assertAlmostEqual(r[-1]['lens_kg_m2'],r[-1]['grown_kg_m2']-r[-1]['melted_kg_m2'],places=12)
    def test_melt_ledger(self):
        c=CoupledIceColumn(.04,8,options=IceOptions(.1,2e-10));r,_=c.integrate(0,.2,1800,30,lambda t:(Boundary(-2 if t<=600 else 2),Boundary(.2 if t<=600 else 2,0)),[600,1200]);self.assertGreater(r[1]['lens_kg_m2'],0);self.assertLess(r[-1]['lens_kg_m2'],r[1]['lens_kg_m2']);self.assertAlmostEqual(r[-1]['lens_kg_m2'],r[-1]['grown_kg_m2']-r[-1]['melted_kg_m2'],places=12)
    def test_boundary_resistance(self):
        a=CoupledIceColumn(.1,2);b=CoupledIceColumn(.1,2,options=IceOptions(reservoir_resistance=1e7));s=a.state([1e4,1e4],[2,2],[0,0]);q,_=a.flux(s,Boundary(2),Boundary(2,0));qq,_=b.flux(s,Boundary(2),Boundary(2,0));self.assertGreater(q[-1],qq[-1]);self.assertGreater(qq[-1],0)
    def test_negative_lens_rejected(self):
        with self.assertRaises(ValueError):CoupledIceColumn(.1,1).state([0],[-1],[-1])
    def test_observation_volume_bound(self):
        from cryogeolab.observation_volume import volume_lower_bound
        np.testing.assert_allclose(volume_lower_bound([2,3,4],[3,3,2]),[1,0,0])
