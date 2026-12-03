import unittest
import numpy as np
from scipy.integrate import quad
from cryogeolab.face_flux import FaceColumn
from cryogeolab.hydrothermal1d import Soil,Boundary,Column
from cryogeolab.face_benchmark import SCHEMES,local_flux

class FaceTests(unittest.TestCase):
    def test_uniform_and_hydrostatic(self):
        s=Soil()
        for scheme in SCHEMES:
            c=FaceColumn(.3,10,s,scheme=scheme);w=s.retention(c.z-1);t=np.full(10,2.)
            np.testing.assert_allclose(c.fluxes(w,t,Boundary(),Boundary())[0],0,atol=1e-15)
            w=np.full(10,.25);k=s.state(w,t)[3][0];b=Boundary(2,k)
            np.testing.assert_allclose(c.fluxes(w,t,b,b)[0],k,rtol=1e-10)
    def test_warm_kirchhoff(self):
        a=local_flux();m=a[a.scheme.isin(['path','split_path'])]
        self.assertLess(m.relative_error.max(),1e-4)
    def test_path_symmetry(self):
        s=Soil();c=FaceColumn(.2,2,s,scheme='path');a=np.array([-1.,-2.]);b=np.array([-20.,-5.]);ha=a-100;hb=b-1
        np.testing.assert_allclose(c.mobility(a,b,ha,hb),c.mobility(b,a,hb,ha),rtol=1e-12)
    def test_split_zero_crossing(self):
        s=Soil();c=FaceColumn(.2,2,s,scheme='split_path',gravity=False);w=np.array([.25,.25]);t=np.array([-.5,1.]);h=s.head(.25);hl=s.state(w,t)[2]
        exact=-quad(lambda v:float(s.state(np.array([.25]),np.array([(v-h)/__import__('cryogeolab.hydrothermal1d',fromlist=['BETA']).BETA]))[3][0]),hl[0],h,epsabs=1e-16,epsrel=1e-10)[0]/c.dz
        q=c.fluxes(w,t,Boundary(),Boundary())[0][1];self.assertLess(abs(q/exact-1),1e-4)
    def test_legacy_identical(self):
        s=Soil();c=FaceColumn(.3,5,s,scheme='harmonic');b=Column(.3,5,s);w=np.linspace(.2,.3,5);t=np.linspace(-1,2,5)
        for a,x in zip(c.fluxes(w,t,Boundary(),Boundary()),b.fluxes(w,t,Boundary(),Boundary())):np.testing.assert_array_equal(a,x)
    def test_conservation(self):
        for scheme in ('geometric','path','split_path'):
            c=FaceColumn(.3,12,Soil(),scheme=scheme);w=np.full(12,.25);t=np.full(12,2.)
            a,b,d=c.advance(w,t,600,Boundary(-3),Boundary(2));self.assertLess(abs(d['water_change_m']-d['water_boundary_m']),1e-10);self.assertLess(abs(d['energy_change_J_m2']-d['energy_boundary_J_m2']),.01)
    def test_invalid_scheme(self):
        with self.assertRaises(ValueError):FaceColumn(.3,10,Soil(),scheme='bad')
