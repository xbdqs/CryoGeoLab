import unittest
import numpy as np
from cryogeolab.multiphase1d import (ice_pressure,pressure_diagnostics,fringe_integral,assign_cold_storage,saturated_cell,MultiphaseColumn,MultiphaseOptions)
from cryogeolab.segregation1d import SegregationLaw,SegregationColumn
from cryogeolab.mechanical1d import MechanicalLaw
from cryogeolab.irreversible1d import CollapseLaw
from cryogeolab.dynamic_benchmark import setup
from cryogeolab.hydrothermal1d import RHO,LF,T0,G
from cryogeolab.thermal import RHO_I
from cryogeolab.open1d import OpenBoundary

class MultiphaseTests(unittest.TestCase):
    def make(self,options=MultiphaseOptions(),t=None):
        s=setup('dynamic');h=np.full(8,s.from_water(.25));law=MechanicalLaw(modulus_pa=5e6,load_pa=50000);c=MultiphaseColumn(.04,8,s,law,h,CollapseLaw(2.5,50),options=options);t=np.linspace(-.9,.9,8) if t is None else np.broadcast_to(t,h.shape).copy();c.soil.initialize(h,t);return c,h,t
    def test_clapeyron(self):
        p=np.array([-1e5,0,1e5]);t=np.array([-.1,-.5,-1]);np.testing.assert_allclose(ice_pressure(p,t)/RHO_I-p/RHO,-LF*t/T0,atol=1e-12)
    def test_head_cancellation(self):
        c,h,t=self.make();a=c.soil.state(h,t);d=pressure_diagnostics(h,t,a,50000);m=t<0;np.testing.assert_allclose(d['pi_pa'][m],RHO_I*G*h[m],atol=1e-8);self.assertTrue(np.isnan(d['pi_pa'][~m]).all())
    def test_exact_fringe(self):
        sg=SegregationLaw();e=np.array([0,.003,.014,.021,.04]);z=(e[:-1]+e[1:])/2;t=-2+100*z;v=fringe_integral(t,z,e,(-2,2),sg,50000);self.assertAlmostEqual(v.sum(),sg.effective_sp(50000)*100,places=20);self.assertTrue((v>=0).all())
    def test_reverse_gradient(self):
        sg=SegregationLaw();e=np.linspace(0,.04,5);z=(e[:-1]+e[1:])/2;np.testing.assert_allclose(fringe_integral(2-100*z,z,e,(2,-2),sg,50000),0)
    def test_cold_projection(self):
        v=assign_cold_storage([1.,2.,3.],[-.2,.1,.3],[0,1,2]);np.testing.assert_allclose(v,[6,0,0]);np.testing.assert_allclose(assign_cold_storage([1,2],[.1,.2],[0,1]),0)
    def test_saturated_cell(self):
        for rigid in (True,False):
            s=saturated_cell(-.5,.1,rigid=rigid);self.assertLess(abs(s['volume_residual']),1e-12);self.assertLess(abs(s['clapeyron_residual_J_kg']),1e-8);self.assertEqual(s['strain']==0,rigid)
        self.assertGreater(saturated_cell(-.1,.1,rigid=True)['pw_pa'],saturated_cell(-.1,.1)['pw_pa'])
    def test_pressure_domain_flag(self):
        self.assertFalse(saturated_cell(-.1,.5,rigid=True)['linear_compressibility_valid']);self.assertTrue(saturated_cell(-1.,.5)['negative_absolute_water_pressure'])
    def test_old_reduction(self):
        c,h,t=self.make(MultiphaseOptions(False,0,0));old=SegregationColumn(.04,8,c.soil.base,c.soil.law,h,c.soil.collapse,gravity=False);old.soil.initialize(h,t);b=(OpenBoundary(-1),OpenBoundary(1));x,y,_=old.step(h,t,1,*b);u,v,_=c.step(h,t,1,*b);np.testing.assert_allclose(x,u,atol=1e-12);np.testing.assert_allclose(y,v,atol=1e-12)
    def test_collapse_and_conservation(self):
        c,h,t=self.make(MultiphaseOptions(True,.5,0),1.);c.soil.lens=np.full(8,.001);c.soil.grown=c.soil.lens.copy();a=c.soil.state(h,t);u,v,m,_,_=c.local_transfer(h,t,5,OpenBoundary(1),OpenBoundary(1));d=m.state(u,v);self.assertGreater(m.extra_collapse.sum(),0);np.testing.assert_allclose(m.extra_collapse,.5*RHO/RHO_I*m.lens_melted);np.testing.assert_allclose(d['W'],a['W'],atol=3e-12,rtol=0);np.testing.assert_allclose(d['H'],a['H'],atol=5e-5,rtol=0);np.testing.assert_allclose(d['stress'],50000,atol=1e-8);np.testing.assert_allclose(c.soil.extra_collapse,0);m=m.committed(u,v);np.testing.assert_allclose(m.state(u,v)['plastic'],m.permanent+m.extra_collapse,atol=1e-12)
    def test_resistance(self):
        c,h,t=self.make(MultiphaseOptions(True,0,1e8));c.soil.lens=np.full(8,.001);c.soil.grown=c.soil.lens.copy();q,f,_,_=c.fluxes(h,t,OpenBoundary(-1),OpenBoundary(1));d=c.fork();d.soil.options=MultiphaseOptions(True,0,0);q0,f0,_,_=d.fluxes(h,t,OpenBoundary(-1),OpenBoundary(1));self.assertTrue((abs(q[1:-1])<=abs(q0[1:-1])).all());self.assertTrue((abs(q[1:-1])<abs(q0[1:-1])).any());np.testing.assert_allclose(f[1:-1]-f0[1:-1],RHO*(q[1:-1]-q0[1:-1])*(LF+4180*np.where(q0[1:-1]>=0,t[:-1],t[1:])),atol=1e-10)
