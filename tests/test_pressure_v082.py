import unittest
import numpy as np
from cryogeolab.pressure1d import PressureSoil,PressureColumn,logarithmic_mean
from cryogeolab.hydrothermal1d import Soil,Boundary
from cryogeolab.face_flux import FaceColumn
from cryogeolab.pressure_benchmark import saturated,transient_saturated

class PressureTests(unittest.TestCase):
    def test_storage_inverse(self):
        s=PressureSoil();h=np.array([-100.,-2.,-.1,0.,.2,1.,10.]);np.testing.assert_allclose(s.from_water(s.storage(h)),h,atol=1e-10,rtol=1e-10)
    def test_phase_partition(self):
        s=PressureSoil();h=np.array([-1.,0.,1.,10.]);w,l,i,hl,k,H=s.pressure_state(h,np.full(4,-1.));np.testing.assert_allclose(w,l+i,atol=1e-15);self.assertTrue((i>=0).all());self.assertTrue((k<=s.ks).all())
    def test_unsaturated_state(self):
        s=PressureSoil();base=Soil();w=np.linspace(.1,.4,10);t=np.linspace(-5,5,10);a=s.pressure_state(s.from_water(w),t);b=base.state(w,t)
        for x,y in zip(a[1:],b):np.testing.assert_allclose(x,y,rtol=1e-10,atol=1e-12)
    def test_stable_log_mean(self):
        a=np.array([1.,1.,1e-8,0.]);b=np.array([1.,1.+1e-12,1e-4,1.]);x=logarithmic_mean(a,b);np.testing.assert_allclose(x[:2],[1.,1.+.5e-12],rtol=1e-13);self.assertAlmostEqual(x[2],(b[2]-a[2])/np.log(b[2]/a[2]));self.assertEqual(x[3],0.);np.testing.assert_allclose(x,logarithmic_mean(b,a))
    def test_legacy_face_flux(self):
        s=PressureSoil();w=np.array([.2,.25,.27,.3]);t=np.array([-3.,-1.,.3,2.]);h=s.from_water(w)
        for scheme in ('harmonic','geometric','arithmetic','logarithmic','path','split_path'):
            c=PressureColumn(.3,4,s,scheme=scheme);b=FaceColumn(.3,4,Soil(),scheme=scheme);q,f,ww,H=c.fluxes(h,t,Boundary(),Boundary());q0,f0,H0=b.fluxes(w,t,Boundary(),Boundary());np.testing.assert_allclose(q,q0,rtol=1e-8,atol=1e-15);np.testing.assert_allclose(f,f0,rtol=1e-8,atol=1e-8)
    def test_saturated_analytic(self):
        r=saturated();self.assertLess(r.max_head_error_m.max(),1e-6);self.assertLess(r.water_residual_m.abs().max(),1e-10)
    def test_two_variables(self):
        s=PressureSoil();h=s.from_water(np.full(12,.25));t=np.full(12,2.);ans=[]
        for v in ('water','pressure'):
            c=PressureColumn(.3,12,s,scheme='split_path',variable=v);a,b,d=c.advance(h,t,900,Boundary(-3),Boundary(2));ans.append((s.storage(a),b));self.assertLess(abs(d['water_change_m']-d['water_boundary_m']),1e-9);self.assertLess(abs(d['energy_change_J_m2']-d['energy_boundary_J_m2']),.01)
        np.testing.assert_allclose(ans[0][0],ans[1][0],atol=1e-9);np.testing.assert_allclose(ans[0][1],ans[1][1],atol=1e-7)
    def test_positive_head_mobility(self):
        c=PressureColumn(.2,2,PressureSoil(),scheme='split_path');h=np.array([1.,2.]);t=np.array([2.,2.]);np.testing.assert_allclose(c.mobility(h[:1],h[1:],h[:1],h[1:]),[c.soil.ks],rtol=1e-12)
    def test_cross_saturation(self):
        s=PressureSoil(ks=0);c=PressureColumn(.2,2,s,scheme='harmonic',advection=False);h=np.array([-.01,1.]);w=s.storage(h);q=(s.saturated+.0001-w[0])*c.dz/600
        a,b,d=c.advance(h,np.full(2,2.),600,Boundary(2,q),Boundary(2));self.assertAlmostEqual(a[0],1.,places=5);self.assertLess(abs(d['water_change_m']-d['water_boundary_m']),1e-9)
    def test_saturated_transient(self):
        a=transient_saturated();self.assertTrue(np.all(np.diff(a.pressure_rmse_m)<0));self.assertLess(a.pressure_rmse_m.iloc[-1],.0002);self.assertLess(a.water_residual_m.abs().max(),1e-8)
    def test_invalid_storage(self):
        with self.assertRaises(ValueError):PressureSoil(specific_storage=0)
