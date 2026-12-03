import unittest
import numpy as np
from cryogeolab.hydrothermal1d import Soil, Column, Boundary, RHO, LF, CW
from cryogeolab.heat1d import HeatColumn,PhaseLaw
class HydrothermalTests(unittest.TestCase):
    def test_retention_inverse(self):
        s=Soil();w=np.linspace(.04,.44,50);np.testing.assert_allclose(s.retention(s.head(w)),w,atol=1e-12)
    def test_phase_partition(self):
        s=Soil();w=np.full(5,.25);t=np.linspace(-5,2,5);l,i,h,k,H=s.state(w,t);np.testing.assert_allclose(l+i,w);self.assertTrue(np.all(i>=-1e-15));self.assertTrue(np.all(np.diff(l)>=0));self.assertTrue(np.all(k>=0));self.assertAlmostEqual(i[-1],0)
    def test_ice_impedance(self):
        from dataclasses import replace
        s=Soil();w=np.array([.25]);t=np.array([-.5]);self.assertLess(s.state(w,t)[3][0],replace(s,impedance=0).state(w,t)[3][0])
    def test_hydrostatic(self):
        s=Soil();c=Column(.3,15,s);w=s.retention(c.z-1);t=np.full(c.n,4.);q,f,H=c.fluxes(w,t,Boundary(),Boundary());np.testing.assert_allclose(q,0,atol=1e-16);a,b,d=c.step(w,t,3600,Boundary(),Boundary());np.testing.assert_allclose(a,w);np.testing.assert_allclose(b,t)
    def test_steady_throughflow(self):
        s=Soil();c=Column(.3,15,s);w=np.full(c.n,.25);t=np.full(c.n,4.);k=s.state(w,t)[3][0];b=Boundary(4,k);q,f,H=c.fluxes(w,t,b,b);np.testing.assert_allclose(q,k);np.testing.assert_allclose(f,RHO*k*(LF+CW*4));a,tt,d=c.step(w,t,3600,b,b);np.testing.assert_allclose(a,w);np.testing.assert_allclose(tt,t)
    def test_injection_conservation(self):
        c=Column(.3,15,Soil());w=np.full(c.n,.25);t=np.full(c.n,4.);a,b,d=c.step(w,t,3600,Boundary(4,1e-7),Boundary());self.assertAlmostEqual(d['water_change_m'],.00036,places=10);self.assertLess(abs(d['energy_change_J_m2']-d['energy_boundary_J_m2']),.01)
    def test_warm_heat_limit(self):
        s=Soil(ks=0);c=Column(.3,15,s);hc=HeatColumn(.3,15,s.conductivity,PhaseLaw(capacity=s.capacity));w=np.full(c.n,.25);t=np.full(c.n,4.);a,b,d=c.step(w,t,3600,Boundary(8),Boundary(2));expected,*_=hc.step(t,3600,8,2);np.testing.assert_allclose(b,expected,atol=1e-8);np.testing.assert_allclose(a,w)
    def test_freezing_conservation(self):
        c=Column(.3,15,Soil());w=np.full(c.n,.25);t=np.full(c.n,2.);times=np.arange(13)*3600;W,T,D=c.integrate(w,t,times,[Boundary(-3)]*13,[Boundary(2)]*13);self.assertLess(abs((W[-1]-w).sum()*c.dz),1e-9);self.assertLess(abs(sum(d['energy_change_J_m2']-d['energy_boundary_J_m2'] for d in D)),.02);self.assertGreater(W[-1].max(),.25);self.assertLess(T[-1].min(),0)
    def test_invalid_state(self):
        with self.assertRaises(ValueError): Soil().head(.5)
        with self.assertRaises(ValueError): Soil(n=1)
        with self.assertRaises(ValueError): Column(0,3,Soil())
    def test_inflow_requires_temperature(self):
        c=Column(.3,3,Soil());
        with self.assertRaises(ValueError):c.fluxes(np.full(3,.25),np.ones(3),Boundary(water_flux=1e-7),Boundary())
